"""fix1126-d: the repair rules proven in attr-pri1/2/3/4 (11-26).

Each function here is called from the detector it belongs to (structural_facts)
or from the graph/evidence layer; nothing here monkeypatches a module.  The
code follows the four attribution jobs' verified counterfactual patches:
attr-pri1 ``patch_fix.py`` (FIX-1..4), attr-pri2 ``patch_all.py`` (the adopted
CF_FIX set), attr-pri3 ``patches/patch_all.py`` (a1,c2,c2rep,d1,fp,b1) and
attr-pri4 ``patches/patch_all.py`` (search,d1,ide,reads,misc).  Where two jobs
touched the same function they are merged here so they cannot cancel.

The rules use only recorded forms (command text, result text, tool arguments,
paths); no trace/unit names are written in.
"""
from __future__ import annotations

import bisect
import difflib
import json
import os
import posixpath
import re
from collections import defaultdict
from typing import TYPE_CHECKING

from src.engine.detection.redundancy import kinds
from src.engine.detection.redundancy import structural_facts as sf
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.modeling.observation.background import arguments_dict

if TYPE_CHECKING:
    from src.engine.modeling.graph.edges import CausalGraph
    from src.engine.modeling.graph.nodes import BehaviorNode
    from src.engine.modeling.graph.queries import GraphIndex


# ===========================================================================
# shared helpers
# ===========================================================================

def _params(facts, call_id):
    adapted = facts.adapted.get(call_id) if facts is not None else None
    if adapted is None:
        return {}
    value = arguments_dict(adapted.parameters)
    return dict(value) if isinstance(value, dict) else {}


def _command(facts, call_id):
    adapted = facts.adapted.get(call_id) if facts is not None else None
    return (getattr(adapted.tool_action, "command", None) or "") if adapted is not None else ""


def _cwd(facts, call_id):
    adapted = facts.adapted.get(call_id) if facts is not None else None
    if adapted is None:
        return ""
    params = _params(facts, call_id)
    for key in ("workdir", "Cwd", "cwd"):
        value = params.get(key)
        if isinstance(value, str) and value:
            return value.replace("\\", "/").rstrip("/")
    return str(getattr(adapted, "cwd", "") or "").replace("\\", "/").rstrip("/")


def _span_events(facts, prior, call):
    lo = facts._request_at.get(prior)
    hi = facts._request_at.get(call)
    if lo is None or hi is None or hi <= lo:
        return []
    return [event for event in facts.events[lo + 1:hi]
            if getattr(event, "kind", "") in ("tool_result", "message", "tool_call",
                                              "prompt", "lifecycle_event")]


def _text_of(event):
    content = getattr(event, "content", None)
    if isinstance(content, str):
        return content
    arguments = getattr(event, "arguments", None) or getattr(event, "arguments_raw", None)
    if isinstance(arguments, str):
        return arguments
    if arguments is not None:
        return json.dumps(arguments, ensure_ascii=False)
    return ""


def _result_body(facts, call_id, before=None):
    return "\n".join(_text_of(event) for _, event in facts.results_of(call_id, before))


def _node_text(node, idx):
    if idx is None:
        return node.what or ""
    texts = []
    for result in idx.results_for(node):
        text = (result.what or "").removeprefix("tool result: ")
        excerpt = (result.entity_keys or {}).get("result_excerpt") or ""
        texts.append(text if len(text) >= len(excerpt) else excerpt)
    return max(texts, key=len) if texts else ""


def _completed(node, idx):
    results = idx.results_for(node) if idx is not None else []
    return bool(results) and all(result.status == "completed" for result in results)


def _failed(node, idx):
    results = idx.results_for(node) if idx is not None else []
    return bool(results) and any(result.status == "failed" for result in results)


_SOFT_SUCCESS_FAIL = re.compile(
    r"(?i)script failed|traceback|error:|failed to apply|patch failed|rejected|denied|"
    r"blocked|cancelled|not applied|no such file|command not found")
_SOFT_SUCCESS_HEAD = re.compile(r"\A\s*(?:tool result:\s*)?(?:Script completed\b|Plan updated\b)")


def _settled_success(node, idx) -> bool:
    """A call that settled without failure, including Codex ``exec`` success.

    Codex code-mode results keep ``status='unknown'`` even when the script
    completed (the export carries ``Script completed`` instead of a status).
    D.1/B.1 need the write to have taken effect; treat that explicit receipt as
    success, exactly as the low-efficiency F.2 soft-success rule does.
    Specific fix (attr95-1128 C-002); a failed receipt or a failed status is
    never success.
    """
    results = idx.results_for(node) if idx is not None else []
    if not results or any(result.status == "failed" for result in results):
        return False
    if all(result.status == "completed" for result in results):
        return True
    if sf._is_domestic(node):
        return False
    soft = 0
    for result in results:
        if result.status == "completed":
            continue
        text = (result.what or "").removeprefix("tool result: ")
        if _SOFT_SUCCESS_FAIL.search(text):
            return False
        explicit = bool(_SOFT_SUCCESS_HEAD.match(text))
        plain_complete = (str((result.entity_keys or {}).get("result_status") or "") == "complete"
                          and bool(text.strip()))
        if not (explicit or plain_complete):
            return False
        soft += 1
    return soft > 0


def _path_of(node):
    return sf._normalized_file_path(node)


def _path_key(path):
    return str(path).replace("\\", "/").rstrip("/").casefold()


def _same_path(first, second):
    from src.engine.modeling.observation.evidence import may_be_same_file

    if not first or not second:
        return False
    left = str(first).replace("\\", "/").rstrip("/").casefold()
    right = str(second).replace("\\", "/").rstrip("/").casefold()
    if left == right:
        return True
    return bool(may_be_same_file(left, right))


def _names_path(command, path):
    if not isinstance(command, str) or not command or not path:
        return False
    norm_cmd = command.replace("\\", "/")
    norm_path = path.replace("\\", "/").rstrip("/")
    if norm_path in norm_cmd:
        return True
    parts = [part for part in norm_path.split("/") if part]
    for count in (2, 3):
        if len(parts) >= count:
            suffix = "/".join(parts[-count:])
            if len(suffix) >= 12 and suffix in norm_cmd:
                return True
    return False


def _text_names_exact_file_token(text, filename):
    """Whether text names a file token without matching a longer neighbour name."""
    if not isinstance(text, str) or not text or not filename:
        return False
    token = re.escape(str(filename).replace("\\", "/").rsplit("/", 1)[-1])
    return bool(re.search(r"(?<![A-Za-z0-9_+.@-])" + token + r"(?![A-Za-z0-9_+.@-])", text, re.I))


def _writer_lease_active(lease, *, when, resource_id):
    """A live-writer lease protects only its own resource during its interval."""
    if not lease or resource_id != lease.get("resource_id"):
        return False
    try:
        moment = float(when)
        start = float(lease.get("lease_start"))
        end_value = lease.get("lease_end")
        end = float("inf") if end_value is None else float(end_value)
    except (TypeError, ValueError):
        return False
    return start <= moment <= end


def _visible_items(graph):
    facts = graph.facts
    if facts is None:
        return {}
    return getattr(facts, "_visible", {}) or {}


def _idx_cache(idx):
    """Scratch dict attached to one GraphIndex (one replay trace per process)."""
    cache = getattr(idx, "_d1126d_cache", None)
    if cache is None:
        cache = {}
        try:
            idx._d1126d_cache = cache
        except AttributeError:
            pass
    return cache


def _execution_nodes(idx):
    cache = _idx_cache(idx)
    nodes = cache.get("execution_nodes")
    if nodes is None:
        nodes = {}
        for node in idx.nodes_of_kind("tool_execution"):
            cid = (node.entity_keys or {}).get("call_id")
            if cid:
                nodes[cid] = node
        cache["execution_nodes"] = nodes
    return nodes


def _invalidating_times(idx):
    """(user-message times, context-reset times) for the invalidation scan."""
    cache = _idx_cache(idx)
    times = cache.get("invalidating_times")
    if times is None:
        times = (
            [when for when, _text_value in sf._d1_user_messages(idx)],
            [node.when_start for node in idx.nodes_of_kind("lifecycle_event")
             if (node.entity_keys or {}).get("reset_kind") in {"context_reset", "context_trim"}],
        )
        cache["invalidating_times"] = times
    return times


# ===========================================================================
# attr-pri1: repeated reads of an externally living worktree / repo state
# ===========================================================================

_ACTIVE_RE = re.compile(r"\bworking\b|\brunning\b|\bactive\b|in[ -]progress|still (?:running|working)", re.I)
_DONE_RE = re.compile(r"\bdone\b|\bexited\b|\bcompleted\b|finished", re.I)
_GIT_STATE_OP = re.compile(
    r"\bgit\s+(?:push|fetch|pull|merge|rebase|reset|commit|checkout|switch|stash|add|rm|mv|cherry-pick|revert)\b")
_GIT_REPO_READ = re.compile(r"\bgit\s+(?:status|diff|log|branch|show)\b")


def _worktree_tokens(facts, call_id):
    tokens = []
    for match in re.finditer(r"-C\s+([^\s;&|]+)", _command(facts, call_id)):
        token = match.group(1).rstrip("/").replace("\\", "/").rsplit("/", 1)[-1]
        if len(token) > 2:
            tokens.append(token)
    return tokens


def _observed_active_in(events, tokens):
    if not tokens:
        return False
    for event in events:
        if getattr(event, "kind", "") != "tool_result":
            continue
        text = _text_of(event)
        for token in tokens:
            start = 0
            while True:
                index = text.find(token, start)
                if index < 0:
                    break
                window = text[max(0, index - 160): index + 160]
                if _ACTIVE_RE.search(window) and not _DONE_RE.search(window):
                    return True
                start = index + len(token)
    return False


def _observed_active(facts, prior, call):
    return _observed_active_in(_span_events(facts, prior, call), _worktree_tokens(facts, call))


def _observed_branch(body):
    match = re.search(r"##\s+([^\s.\[:]+)", body or "", re.M)
    if not match:
        return None
    branch = match.group(1)
    return None if branch in {"HEAD"} else branch


def _repo_ref_changed(facts, prior, call):
    command = _command(facts, call)
    if "-C " in command or not _GIT_REPO_READ.search(command):
        return False
    branch = _observed_branch(_result_body(facts, prior))
    if not branch:
        return False
    pattern = re.compile(r"(?<![\w/-])" + re.escape(branch) + r"(?![\w/-])")
    remote = "origin/" + branch
    for event in _span_events(facts, prior, call):
        kind = getattr(event, "kind", "")
        text = _text_of(event)
        if kind == "tool_call":
            if _GIT_STATE_OP.search(text) and pattern.search(text):
                return True
        elif kind == "tool_result":
            if "[deleted]" in text and remote in text:
                return True
    return False


def _budget_differs(facts, prior, call):
    """Different budgets make two otherwise identical requests different (A.1).

    fix1126-d merge: only when the command text is the same.  A tail/head
    subset read (definition A.1 last clause) has different arguments by
    design; a budget difference there must not cancel the repeat (attr-pri2
    P2-7 tanakaryota m5536 vs m5517).
    """
    if _command(facts, prior) != _command(facts, call):
        return False
    first = _params(facts, prior).get("max_output_tokens")
    second = _params(facts, call).get("max_output_tokens")
    return first is not None and second is not None and first != second


def repeat_suppressed_extra(facts, prior_call_id, call_id):
    """A repeat still carries information: the observed worktree is alive,
    the repo state moved, or the request budget is not the same request."""
    if facts is None or not prior_call_id or not call_id:
        return False
    try:
        return (_observed_active(facts, prior_call_id, call_id)
                or _repo_ref_changed(facts, prior_call_id, call_id)
                or _budget_differs(facts, prior_call_id, call_id))
    except Exception:  # noqa: BLE001 - a malformed record never creates a fact
        return False


_SESSION_TOOLS = {"write_stdin", "wait", "functions.wait", "write_stdin_tool"}
_CURRENT_DEAD = re.compile(
    r"(?i)unknown process(?: id)?|no longer running|not running|session ended")
_END_RE = re.compile(
    r"Process exited with code\s+-?\d+|Timeout waiting for:|\[background end\]|"
    r"Session ended|process (?:\d+ )?(?:is )?(?:not running|no longer running)", re.I)


def _session_of(facts, call_id):
    params = _params(facts, call_id)
    for key in ("session_id", "cell_id", "sessionId", "cellId"):
        value = params.get(key)
        if value is not None and str(value) != "":
            return str(value)
    return None


def _tool_of(facts, call_id):
    adapted = facts.adapted.get(call_id) if facts is not None else None
    return (getattr(adapted.tool_action, "tool_name", None) or "") if adapted is not None else ""


def _task_ended(facts, call_id, sessions=None):
    """A poll/capture of a task the record already showed ended (A1.4)."""
    tool = _tool_of(facts, call_id)
    position = facts._request_at.get(call_id)
    if position is None:
        return False
    if tool in _SESSION_TOOLS or "write_stdin" in tool:
        own_texts = [_text_of(event) for _, event in facts.results_of(call_id)]
        # fix1126-d narrowing: the current poll must itself be a dead/unknown
        # receipt.  A poll that returns real output is new information even
        # if the task ended during it (ERC-3 m14244 was label 0).
        if not own_texts or not any(_CURRENT_DEAD.search(text) for text in own_texts):
            return False
        if any(len(text.strip()) > 200 for text in own_texts):
            return False
        if sessions is None:
            sessions = {}
        session = sessions.get(call_id)
        if session is None:
            session = _session_of(facts, call_id)
            sessions[call_id] = session
        if not session:
            return False
        for other, other_pos in list(facts._request_at.items()):
            if other == call_id or other_pos >= position:
                continue
            if other not in sessions:
                sessions[other] = _session_of(facts, other)
            if sessions[other] != session:
                continue
            for _, event in facts.results_of(other):
                if _END_RE.search(_text_of(event)):
                    return True
        return False
    return False


def zero_info_repeat_extra(graph, idx):
    """FIX-4 (write_stdin on an ended session) + read_lints repeat receipt."""
    facts = {}
    if graph.facts is None:
        return facts
    sessions = {}
    for call in idx.nodes_of_kind("tool_execution"):
        call_id = (call.entity_keys or {}).get("call_id")
        if not call_id:
            continue
        try:
            if _task_ended(graph.facts, call_id, sessions):
                facts[call.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                    category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                    rationale=("structural: zero_info_repeat — poll/capture of a task "
                               "the record already showed ended"),
                )
        except Exception:  # noqa: BLE001
            continue
    facts.update(read_lints_repeat(graph, graph.facts))
    return facts


# ===========================================================================
# attr-pri4: IDE interface receipts carry no tool output
# ===========================================================================

_VSCODE = re.compile(r'\A\s*\{\s*"vscodeToolId"')
_READ_RECEIPT = re.compile(
    r"\A\s*Read \[\]\(file://[^)]*?\)(?:,\s*lines\s+\d+\s+to\s+\d+)?\s*\Z")
_TOOLCALL_NULL = re.compile(r'"toolCallResult"\s*:\s*null')


def _ide_receipt(text):
    body = (text or "").strip()
    if not body:
        return False
    if _VSCODE.match(body) and _TOOLCALL_NULL.search(body):
        return True
    return bool(_READ_RECEIPT.match(body))


def _receipt_prior_has_body(graph, node):
    """A covering observation whose result carries real content."""
    call_id = (node.entity_keys or {}).get("call_id")
    position = graph.facts.request_at(call_id)
    if position is None:
        return False
    try:
        entries = graph.facts.valid_observations(call_id, position)
    except Exception:  # noqa: BLE001 - no usable prior list
        return False
    for entry in entries:
        cid = entry.get("call_id")
        results = graph.facts.results_of(cid, position)
        if results and not all(_ide_receipt(event.content) for _, event in results):
            return True
    return False


def ide_receipt_filter(graph, facts):
    """Remove noop_write / zero_info_repeat / repetition_read verdicts for a
    unit whose own result is an IDE completion receipt (no tool output).

    fix1126-d narrowing: a repetition_read whose coverage is backed by a prior
    observation with a real body stays — the receipt proves this call ran and
    its requested range is still covered (JFernandoLe m0029 was a TP; the
    Firedogs m0009c09 FP had only another receipt as its prior).
    """
    if not facts or graph.facts is None:
        return facts
    for node_id in list(facts):
        node = graph.nodes.get(node_id)
        if node is None or node.kind not in ("tool_execution", "tool_result"):
            continue
        call_id = (node.entity_keys or {}).get("call_id")
        if not call_id:
            continue
        results = graph.facts.results_of(call_id)
        if not results:
            continue
        if not any(_ide_receipt(event.content) for _, event in results):
            continue
        verdict = facts[node_id]
        rationale = getattr(verdict, "rationale", "") or ""
        # fix1126-c's receipt-only check repeat is deliberate: both results
        # are IDE receipts and nothing changed between (pilot mentat
        # m0013c08/m0017c01/m0017c02, elonehoo m0007c17 are TPs).
        if "completed check receipt" in rationale or "no-error receipt" in rationale:
            continue
        if getattr(verdict, "kind", "") == kinds.REPETITION_READ \
                and _receipt_prior_has_body(graph, node):
            continue
        del facts[node_id]
    return facts


# ===========================================================================
# attr-pri3: A.1 content coverage (shell/native reads whose body is repeated)
# ===========================================================================

_LINE_PREFIX = re.compile(r"^\s*\d+(?:→|\t|:|-|\s*\|\s?)")
_SYSTEM_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)
_RQ4_MEMO_SPACES = frozenset({"texts", "lines", "positions", "features"})
_LEGACY_CACHE_NAMES = frozenset(
    {"_TEXT_CACHE", "_LINES_CACHE", "_INDEX_CACHE", "_SHOWN_FEATURES"}
)


def __getattr__(name: str):
    """Old tests clear the retired module tables; resolve them to no state.

    Caching now belongs to each ``GraphIndex`` snapshot.  These names must
    not resurrect a shared table, so a fresh empty mapping is returned and
    nothing is stored on the module.
    """
    if name in _LEGACY_CACHE_NAMES:
        return {}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _memo(idx: GraphIndex, space: str) -> dict[str, object]:
    """The per-snapshot memo namespace named *space*.

    ``GraphIndex`` owns one mapping per immutable graph snapshot, so two
    graphs that reuse a node id can never read each other's evidence.  An
    informal stand-in without the attribute gets a throwaway dict and simply
    no caching.
    """
    if space not in _RQ4_MEMO_SPACES:
        raise ValueError(f"unknown memo space {space!r}")
    spaces = getattr(idx, "_rq4_memo", None)
    if isinstance(spaces, dict):
        memo = spaces.get(space)
        if isinstance(memo, dict):
            return memo
    return {}


def _texts(node: BehaviorNode, idx: GraphIndex) -> list[str]:
    memo = _memo(idx, "texts")
    if node.node_id not in memo:
        out = []
        for result in idx.results_for(node):
            text = (result.what or "").removeprefix("tool result: ")
            excerpt = (result.entity_keys or {}).get("result_excerpt") or ""
            out.append(text if len(text) >= len(excerpt) else excerpt)
        memo[node.node_id] = out
    return list(memo[node.node_id])


def _text(node, idx):
    texts = _texts(node, idx)
    return max(texts, key=len) if texts else ""


# fix1126-g N1-7: Antigravity read results start with a transport header
# (Created At / Completed At / File Path / Total Lines / ...).  It must be
# stripped before the line parser and before the line memo is filled,
# otherwise the first body line is lost and the range coverage is wrong.
_AGY_HEADER_LINE = re.compile(
    r"^(?:Created At:|Completed At:|File Path:|Total Lines:|Total Bytes:"
    r"|Showing lines \d+(?:-| to )\d+"
    r"|The following code has been modified to include a line number\b.*"
    r"|The above content shows the entire contents of the file\.?$)"
)


# Concrete fix (to generalise): MiMo/openvela read results wrap the file in
# <path>/<type>/<content> tags and end with "(End of file - total N lines)".
# Those lines are transport, not file content; leaving them in makes the A.1
# content-coverage proof fail against an earlier plain shell read of the file.
_READ_TEXT_ENVELOPE = re.compile(
    r"^\s*(?:<path>.*(?:</path>)?|<type>.*(?:</type>)?|<content>\s*|</content>\s*"
    r"|\(End of file.*|\(Showing lines .*)$",
    re.IGNORECASE)


_XML_READ_HEADER = re.compile(r"^\s*(?:<path>.*(?:</path>)?|<type>.*(?:</type>)?|<content>\s*)$", re.I)
_XML_READ_FOOTER = re.compile(r"^\s*</content>\s*$", re.I)


def _transport_tail_line(line):
    stripped = (line or "").strip()
    if not stripped:
        return False
    unnumbered = _LINE_PREFIX.sub("", stripped).strip()
    return bool(
        unnumbered.startswith("The above content")
        or re.match(r"^\((?:End of file|Showing lines)\b", unnumbered, re.I)
    )


def _strip_transport_header(text, *, domestic=False):
    """Strip only a proven leading/trailing adapter envelope, never look-alike body."""
    lines = (text or "").splitlines()
    start = 0
    adapter_header = False
    while start < len(lines):
        stripped = lines[start].strip()
        if not stripped or _AGY_HEADER_LINE.match(stripped):
            adapter_header = adapter_header or bool(stripped)
            start += 1
            continue
        break

    xml_start = start
    xml_type = False
    xml_content = False
    if start < len(lines) and lines[start].strip().casefold().startswith("<path>"):
        start += 1
        if start < len(lines) and lines[start].strip().casefold().startswith("<type>"):
            xml_type = True
            start += 1
        if start < len(lines) and lines[start].strip().casefold().startswith("<content>"):
            xml_content = True
            start += 1
    xml_envelope = xml_content

    end = len(lines)
    while end > start and not lines[end - 1].strip():
        end -= 1
    probe = end
    tail_transport = False
    xml_close = False
    while probe > start:
        stripped = lines[probe - 1].strip()
        if _transport_tail_line(stripped):
            tail_transport = True
            probe -= 1
            continue
        if xml_envelope and _XML_READ_FOOTER.match(stripped):
            xml_close = True
            probe -= 1
            continue
        break

    proven_xml = bool(xml_envelope and xml_close and (
        domestic or adapter_header or xml_type or tail_transport))
    if xml_start != start and not proven_xml:
        return text or ""
    if start and not (adapter_header or proven_xml):
        return text or ""

    end = len(lines)
    while end > start and not lines[end - 1].strip():
        end -= 1
    while end > start:
        stripped = lines[end - 1].strip()
        if _transport_tail_line(stripped) or (proven_xml and _XML_READ_FOOTER.match(stripped)):
            end -= 1
            while end > start and not lines[end - 1].strip():
                end -= 1
            continue
        break
    return "\n".join(lines[start:end])


def _lines(text, *, domestic=False):
    out = []
    text = _SYSTEM_REMINDER.sub("", (text or "").removeprefix("tool result: "))
    text = _strip_transport_header(text, domestic=domestic)
    for line in text.splitlines():
        line = _LINE_PREFIX.sub("", line).strip()
        if not line:
            continue
        if "shortened in this material only" in line or line.startswith("<system-reminder>"):
            continue
        out.append(line)
    return out


def _node_lines(node: BehaviorNode, idx: GraphIndex) -> list[str]:
    memo = _memo(idx, "lines")
    if node.node_id not in memo:
        memo[node.node_id] = _lines(_text(node, idx), domestic=sf._is_domestic(node))
    return list(memo[node.node_id])


def _contains_node(node: BehaviorNode, idx: GraphIndex, sub: list[str]) -> bool:
    memo = _memo(idx, "positions")
    if node.node_id not in memo:
        seq = _node_lines(node, idx)
        positions = {}
        for i, value in enumerate(seq):
            positions.setdefault(value, []).append(i)
        memo[node.node_id] = (tuple(seq), positions)
    seq, positions = memo[node.node_id]
    count = len(sub)
    if not count or count > len(seq):
        return False
    for i in positions.get(sub[0], []):
        if list(seq[i:i + count]) == sub:
            return True
    return False


def _is_read_only_item(item):
    return item.evidence.observation in {
        "file_read", "read_only_command", "search", "list_files", "remote_fetch"}


def _read_plus_fetch(command):
    """fix1126-g damage narrowing: with N1-1 a compound command that also runs
    ``git fetch``/``git pull`` is no longer classified read-only, so its output
    stopped counting as a shown source for A.1 content coverage (b1 cipher-box
    m15250 TP).  Accept a command whose segments are all read-only operations
    plus fetch/pull and a leading cd."""
    from src.engine.semantics import shell_words as sw  # noqa: PLC0415

    if not isinstance(command, str) or not command:
        return False
    text = command.replace("&&", chr(10)).replace(";", chr(10))
    segments = [segment.strip() for segment in text.split(chr(10)) if segment.strip()]
    if not segments:
        return False
    saw_read = False
    for segment in segments:
        words = segment.split()
        if (len(words) > 1 and words[0].casefold() == "git"
                and words[1].casefold() in {"fetch", "pull"}):
            continue
        effect = sw.command_effect(segment)
        if effect == "read_only":
            saw_read = True
            continue
        if effect == "remote" and segment.casefold().startswith("cd "):
            continue
        return False
    return saw_read


def _visible_command(graph, cid):
    facts = graph.facts
    if facts is None:
        return None
    cache = getattr(facts, "_d1126d_commands", None)
    if cache is None:
        cache = {}
        try:
            facts._d1126d_commands = cache
        except AttributeError:
            pass
    if cid not in cache:
        adapted = facts.adapted.get(cid)
        cache[cid] = getattr(getattr(adapted, "tool_action", None), "command", None)
    return cache[cid]


_GIT_WORKTREE_MUTATION = re.compile(
    r"(?i)\bgit\s+(?:rebase|checkout|switch|merge|pull|reset|cherry-pick|revert|stash\s+(?:pop|apply))\b"
)


def _invalidated_between(graph, idx, start_at, end_at, path):
    vis = _visible_items(graph)
    nodes = _execution_nodes(idx)
    for cid, item in vis.items():
        if not (start_at < item.request_at < end_at):
            continue
        if item.evidence.change == "files" and any(
                _same_path(p, path) for p in (item.paths or ())):
            node = nodes.get(cid)
            if node is not None and not _completed(node, idx):
                continue
            return True
        if _names_path(_visible_command(graph, cid), path):
            return True
        mid_cmd = _visible_command(graph, cid)
        if mid_cmd and _GIT_WORKTREE_MUTATION.search(mid_cmd):
            node = nodes.get(cid)
            if node is None or _completed(node, idx):
                return True
    message_times, reset_times = _invalidating_times(idx)
    if any(start_at < when < end_at for when in message_times):
        return True
    return any(start_at < when < end_at for when in reset_times)


def _file_mutated_or_reset_between(graph, idx, start_at, end_at, path):
    """True when the file or worktree was mutated or context was reset between reads
    (does not treat a user message alone as a file mutation)."""
    vis = _visible_items(graph)
    nodes = _execution_nodes(idx)
    for cid, item in vis.items():
        if not (start_at < item.request_at < end_at):
            continue
        if item.evidence.change == "files" and any(
                _same_path(p, path) for p in (item.paths or ())):
            node = nodes.get(cid)
            if node is not None and not _completed(node, idx):
                continue
            return True
        mid_cmd = _visible_command(graph, cid)
        if mid_cmd and _GIT_WORKTREE_MUTATION.search(mid_cmd):
            node = nodes.get(cid)
            if node is None or _completed(node, idx):
                return True
    _message_times, reset_times = _invalidating_times(idx)
    return any(start_at < when < end_at for when in reset_times)


def _a1_content(graph, idx):
    facts = graph.facts
    if facts is None:
        return {}
    vis = _visible_items(graph)
    nodes = {}
    for node in idx.nodes_of_kind("tool_execution"):
        cid = (node.entity_keys or {}).get("call_id")
        if cid:
            nodes[cid] = node
    found = {}
    for cid, item in vis.items():
        node = nodes.get(cid)
        if node is None:
            continue
        keys = node.entity_keys or {}
        if keys.get("evidence_observation") != "file_read":
            continue
        if (sf._tool_name(node) or "") != "Read":
            continue
        path = _path_of(node)
        if not path:
            continue
        unit_lines = _lines(_text(node, idx), domestic=sf._is_domestic(node))
        if len(unit_lines) < 6 or sum(len(x) for x in unit_lines) < 80:
            continue
        candidates = sorted(
            (other for other in vis.values()
             if other.request_at < item.request_at
             and (_is_read_only_item(other)
                  or _read_plus_fetch(_visible_command(graph, other.call_id)))
             and other.call_id != cid
             and other.call_id in nodes
             # fix1126-d narrowing: a native Read of the same shape is the
             # protocol detector's job; this content rule exists for content
             # obtained through another tool (cat/sed/find...).  A same-read
             # repeat in the pilot (winksaville m1706) is label 0.
             and (sf._tool_name(nodes[other.call_id]) or "") != "Read"
             and not facts._same_batch(other.call_id, cid)),
            key=lambda other: other.request_at, reverse=True)
        for other in candidates:
            other_node = nodes[other.call_id]
            if other.paths and not any(_same_path(p, path) for p in other.paths):
                continue
            if not _contains_node(other_node, idx, unit_lines):
                continue
            if _invalidated_between(graph, idx, other.request_at, item.request_at, path):
                continue
            found[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="irrelevant_read", kind=kinds.REPETITION_READ,
                rationale=(
                    "structural: repetition_read — every returned line was already in the earlier "
                    f"result of {other.call_id!r} (content coverage, no invalidating event)"))
            break
    return found


def _union_covers_lines(unit_lines, prior_seqs) -> bool:
    """Whether every line in ``unit_lines`` is covered by contiguous chunks
    (>= 3 lines, or >= 2 at boundaries) across non-invalidated earlier reads."""
    n = len(unit_lines)
    if not n or not prior_seqs:
        return False
    covered = [False] * n
    for seq in prior_seqs:
        if not seq:
            continue
        pos = {}
        for idx_l, line in enumerate(seq):
            pos.setdefault(line, []).append(idx_l)
        i = 0
        while i < n:
            best = 0
            for j in pos.get(unit_lines[i], ()):
                k = 0
                while i + k < n and j + k < len(seq) and unit_lines[i + k] == seq[j + k]:
                    k += 1
                if k > best:
                    best = k
            if best >= 3 or (best >= 2 and (i == 0 or i + best == n)):
                for t in range(i, i + best):
                    covered[t] = True
                i += best
            else:
                i += 1
    return all(covered)


def _a1_contract(graph, idx):
    """Withdraw a formal repetition_read when earlier content contradicts coverage."""
    facts = graph.facts
    if facts is None:
        return {}
    vis = _visible_items(graph)
    nodes = {}
    for node in idx.nodes_of_kind("tool_execution"):
        cid = (node.entity_keys or {}).get("call_id")
        if cid:
            nodes[cid] = node
    out = {}
    for cid, item in vis.items():
        node = nodes.get(cid)
        if node is None:
            continue
        keys = node.entity_keys or {}
        if keys.get("evidence_observation") != "file_read" or (sf._tool_name(node) or "") != "Read":
            continue
        path = _path_of(node)
        if not path:
            continue
        unit_lines = _lines(_text(node, idx), domestic=sf._is_domestic(node))
        if len(unit_lines) < 6:
            continue
        covered = False
        uncertain = False
        saw_file_read = False
        valid_prior_seqs = []
        for other in vis.values():
            if (other.call_id == cid or other.request_at >= item.request_at
                    or not _is_read_only_item(other) or other.call_id not in nodes
                    or facts._same_batch(other.call_id, cid)):
                continue
            if other.paths and not any(_same_path(p, path) for p in other.paths):
                continue
            if other.evidence.observation == "file_read":
                body = _text(nodes[other.call_id], idx)
                # fix1126-d narrowing: a "Read `file`, lines a to b { ..."
                # receipt header makes exact-line coverage fail; that is a
                # formatting difference, not missing content (pilot/b2
                # JFernandoLe m0029 was a TP).
                if body.lstrip().startswith(("Read `", "Read []")):
                    continue
                saw_file_read = True
                if "shortened in this material only" in body:
                    uncertain = True
                    continue
            if _contains_node(nodes[other.call_id], idx, unit_lines):
                if not _file_mutated_or_reset_between(graph, idx, other.request_at, item.request_at, path):
                    covered = True
                    break
                continue
            if other.evidence.observation == "file_read" and not _invalidated_between(
                    graph, idx, other.request_at, item.request_at, path):
                valid_prior_seqs.append(_node_lines(nodes[other.call_id], idx))
        if not covered and not uncertain and saw_file_read and len(valid_prior_seqs) >= 2:
            if _union_covers_lines(unit_lines, valid_prior_seqs):
                covered = True
        if saw_file_read and not covered and not uncertain:
            out[node.node_id] = None
    return out


# ===========================================================================
# attr-pri4: unrecorded search / listing requests (P4-1)
# ===========================================================================

_DISPLAY_KEYS = {"summary", "input", "description", "explanation"}
_LISTING = re.compile(
    r"\A\s*(?:Directory:|No results found|_No matches found_|Found \d|Found [A-Z])")


def _unrecorded_search(adapted):
    if adapted is None or adapted.operation not in {"search", "list_files"}:
        return False
    params = adapted.parameters if isinstance(adapted.parameters, dict) else {}
    if not adapted.request_complete:
        return True
    if params and set(params) <= _DISPLAY_KEYS:
        text = json.dumps(params, ensure_ascii=False).casefold()
        if "undefined" in text or '""' in text or "''" in text:
            return True
    return False


def _search_identity(adapted):
    return (getattr(adapted, "operation", ""),
            json.dumps(adapted.parameters if isinstance(adapted.parameters, dict) else {},
                       sort_keys=True, ensure_ascii=False))


def _listing_body(facts, call_id):
    results = facts.results_of(call_id)
    if len(results) != 1:
        return None
    event = results[0][1]
    if event.result_status != "complete" or not (event.content or "").strip():
        return None
    if getattr(event, "status", "") not in {"success", "unknown"}:
        return None
    if not _LISTING.match(event.content):
        return None
    return event.content


def _batch_key(adapted):
    call = getattr(adapted, "call", None)
    batch = getattr(call, "batch_id", None)
    if batch:
        return ("batch", batch)
    ref = getattr(call, "source_ref", None) or {}
    turn = ref.get("turn_index") if isinstance(ref, dict) else None
    if turn is not None:
        return ("turn", str(getattr(call, "trace_id", "") or ""), turn)
    return None


def _same_batch(adapted, other):
    first, second = _batch_key(adapted), _batch_key(other)
    return first is not None and first == second


def _reset_between(facts, start_pos, end_pos):
    for kind in ("user_message", "full_compaction", "partial_compaction"):
        for item in facts.run_events.events((kind,), end_pos):
            if start_pos < item.position < end_pos:
                return True
    return False


def _write_between(facts, start_pos, end_pos):
    for writer in facts._file_writers:
        if start_pos < writer.request_at < end_pos:
            return True
    for writer in facts._unknown_writers:
        if start_pos < writer.request_at < end_pos:
            return True
    return False


def _rendered_request_unreliable(facts, adapted, executable, node):
    """An earlier same-rendered call returned a different complete body.

    Only then does the rendered text demonstrably fail to determine which
    search/listing it was; a same-body repeat keeps its repetition verdict.
    """
    call_id = (node.entity_keys or {}).get("call_id")
    position = facts.request_at(call_id)
    if position is None:
        return False
    own_body = _listing_body(facts, call_id)
    if own_body is None:
        return False
    identity = _search_identity(adapted)
    for other, other_adapted, other_body in executable:
        if other is node or _search_identity(other_adapted) != identity:
            continue
        other_position = facts.request_at((other.entity_keys or {}).get("call_id"))
        if other_position is None or other_position >= position:
            continue
        if other_body is not None and other_body != own_body:
            return True
    return False


def _valid_search_prior(facts, adapted, executable, node):
    call_id = (node.entity_keys or {}).get("call_id")
    position = facts.request_at(call_id)
    identity = _search_identity(adapted)
    own_body = _listing_body(facts, call_id)
    if own_body is None:
        return None
    best = None
    for other, other_adapted, other_body in executable:
        if other is node or _search_identity(other_adapted) != identity or other_body != own_body:
            continue
        other_call = (other.entity_keys or {}).get("call_id")
        other_position = facts.request_at(other_call)
        if other_position >= position:
            continue
        if _same_batch(adapted, other_adapted):
            continue
        if _reset_between(facts, other_position, position) or _write_between(
                facts, other_position, position):
            continue
        if best is None or other.when_start > best[0].when_start:
            best = (other, other_adapted, other_body)
    if best is None:
        return None
    other, _other_adapted, other_body = best
    for mid, mid_adapted, mid_body in executable:
        if mid is other or mid is node or _search_identity(mid_adapted) != identity:
            continue
        mid_position = facts.request_at((mid.entity_keys or {}).get("call_id"))
        if other.when_start < mid.when_start < node.when_start:
            if mid_body is not None and other_body is not None and mid_body != other_body:
                return None
    return other, _other_adapted


def search_repetition_filter(graph, facts, idx):
    """Do not compare rendered request text when the export lost the request;
    compare the complete result bodies instead, with batch/reset barriers."""
    if graph.facts is None:
        return facts
    executions = [node for node in graph.nodes.values() if node.kind == "tool_execution"]
    executable = []
    for node in executions:
        call_id = (node.entity_keys or {}).get("call_id")
        adapted = graph.facts.adapted.get(call_id)
        if adapted is None or not _unrecorded_search(adapted):
            continue
        body = _listing_body(graph.facts, call_id)
        if body is None:
            continue
        executable.append((node, adapted, body))

    for node in executions:
        if node.node_id not in facts:
            continue
        verdict = facts[node.node_id]
        if getattr(verdict, "kind", "") != kinds.REPETITION_READ:
            continue
        call_id = (node.entity_keys or {}).get("call_id")
        adapted = graph.facts.adapted.get(call_id)
        if adapted is None or not _unrecorded_search(adapted):
            continue
        if _valid_search_prior(graph.facts, adapted, executable, node) is not None:
            continue
        # Never withdraw a verdict on the strength of an unparsable or
        # identical body: the rendered text is only proven not to be the
        # request when an earlier same-rendered call returned a *different*
        # complete body (CeeLav m0011c21 / gonzalopozo m0001c02 were TPs).
        if not _rendered_request_unreliable(graph.facts, adapted, executable, node):
            continue
        del facts[node.node_id]

    added = {}
    for node, adapted, _body in executable:
        prior = _valid_search_prior(graph.facts, adapted, executable, node)
        if prior is None:
            continue
        added[node.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[node.node_id],
            category="irrelevant_read", kind=kinds.REPETITION_READ,
            rationale=("structural: repetition_read — request arguments were not recorded; "
                       "the same rendered request is repeated with no different observation "
                       f"and nothing invalidating in between; prior {prior[0].node_id!r}"))
    for node_id, verdict in added.items():
        facts.setdefault(node_id, verdict)
    return facts


# ===========================================================================
# attr-pri4: read receipts with no body / listings invalidated inside the dir
# ===========================================================================

_NO_BODY = re.compile(
    r"\A\s*(?:<system-reminder>\s*)?(?:Warning: the file exists but is shorter"
    r"|Warning: the file exists but the contents are empty"
    r"|File unchanged since last read)")


def _listing_dir(adapted):
    params = getattr(adapted, "parameters", None)
    if not isinstance(params, dict):
        return None
    for key in ("file_path", "filePath", "directoryPath", "directory_path",
                "relativeWorkspacePath", "path"):
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            return value.replace("\\", "/").rstrip("/")
    return None


def _under(written, directory):
    written = written.replace("\\", "/")
    directory = directory.replace("\\", "/").rstrip("/")
    if not directory:
        return False
    if written == directory or written.endswith("/" + directory):
        return True
    return ("/" + directory.lstrip("/") + "/") in ("/" + written.lstrip("/"))


def read_receipt_filter(graph, facts, idx):
    """A read that returned no body obtained nothing; a directory listing is
    invalidated by any write inside the listed directory."""
    if graph.facts is None or not facts:
        return facts
    for node_id in list(facts):
        node = graph.nodes.get(node_id)
        if node is None or node.kind != "tool_execution":
            continue
        keys = node.entity_keys or {}
        call_id = keys.get("call_id")
        adapted = graph.facts.adapted.get(call_id)
        if adapted is None:
            continue
        results = graph.facts.results_of(call_id)
        if (keys.get("evidence_observation") == "file_read" and results
                and all(_NO_BODY.match(event.content or "") for _, event in results)):
            del facts[node_id]
            continue
        if keys.get("evidence_observation") != "search" or adapted.operation != "list_files":
            continue
        directory = _listing_dir(adapted)
        if not directory:
            continue
        position = graph.facts.request_at(call_id)
        if position is None:
            continue
        entries = graph.facts.valid_observations(call_id, position)
        prior_position = graph.facts.request_at(entries[-1]["call_id"]) if entries else None
        for writer in graph.facts._file_writers:
            if prior_position is not None and writer.request_at <= prior_position:
                continue
            if writer.request_at >= position:
                continue
            paths = set(writer.paths or ())
            for other in getattr(graph.facts, "_directory_writers", ()):
                if other.call_id == writer.call_id:
                    paths |= set(other.paths or ())
            if any(_under(path, directory) for path in paths):
                del facts[node_id]
                break
    return facts


# ===========================================================================
# attr-pri4: Copilot getChangedFiles repeat (request recorded, receipt only)
# ===========================================================================

_GETCHANGED = {"copilot_getchangedfiles", "copilot_get_changed_files"}


def getchanged_repeat(graph, facts):
    if graph.facts is None:
        return {}
    out = {}
    executions = []
    for node in graph.nodes.values():
        if node.kind != "tool_execution":
            continue
        call_id = (node.entity_keys or {}).get("call_id")
        adapted = graph.facts.adapted.get(call_id)
        if adapted is None:
            continue
        raw = str(getattr(adapted.call, "tool_name_raw", None) or "").casefold()
        if raw not in _GETCHANGED:
            continue
        results = graph.facts.results_of(call_id)
        position = graph.facts.request_at(call_id)
        if not results or position is None:
            continue
        executions.append((position, node, adapted,
                           json.dumps(adapted.parameters, sort_keys=True, default=str),
                           results[-1][0], results[-1][1]))
    executions.sort(key=lambda item: item[0])
    for position, node, _adapted, signature, _result_position, _event in executions:
        prior = None
        for other_position, other, _oa, other_signature, other_result, _oe in executions:
            if other is node or other_signature != signature or other_position >= position:
                continue
            if str(other.session_id or "") != str(node.session_id or ""):
                continue
            if other_result >= position:
                continue
            prior = (other, other_result)
        if prior is None:
            continue
        if any(prior[1] < item.position < position
               for kind in ("user_message", "full_compaction", "partial_compaction")
               for item in graph.facts.run_events.events((kind,), position)):
            continue
        if any(prior[1] < writer.request_at < position for writer in graph.facts._file_writers):
            continue
        out[node.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[node.node_id],
            category="irrelevant_read", kind=kinds.REPETITION_READ,
            rationale=("structural: identical recorded getChangedFiles request, "
                       f"receipt delivered before; prior {prior[0].node_id!r}"))
    return out


# ---------------------------------------------------------------------------
# fix1126-g N2-6: A.1 exact read-only repeat — same tool and exact arguments,
# same result text (ids ignored), no user message and no write of the file in
# between.  Covers native repeat reads, identical test/status commands and
# browser tool repeats.
# ---------------------------------------------------------------------------
_READ_ONLY_HEADS = re.compile(
    r"(?i)^\s*(?:rtk\s+)?(?:git\s+(?:status|diff|log|show|branch|remote|rev-parse)|ls|cat|head|tail|"
    r"grep|rg|sed\s+-n|awk|wc|find|pwd|which|command\s+-v|env|printenv|"
    r"npm\s+(?:test|run)|pnpm\s+(?:test|run|exec)|yarn\s+(?:test|run)|"
    r"cargo\s+(?:test|check|clippy|build|fmt)|pytest|python\s+-m\s+pytest|"
    r"vitest|jest|mvn|gradle|dotnet\s+(?:test|build)|go\s+(?:test|build|vet)|"
    r"make|cmake|ninja|tsc|eslint|ruff|mypy)\b")

_CHECK_COMMAND = re.compile(
    r"(?i)^\s*(?:rtk\s+)?(?:npm\s+(?:test|run)|pnpm\s+(?:test|run|exec)|yarn\s+(?:test|run)|"
    r"cargo\s+(?:test|check|clippy|build)|pytest|python\s+-m\s+pytest|vitest|jest|"
    r"mvn|gradle|dotnet\s+(?:test|build)|go\s+(?:test|build|vet)|make|cmake|ninja|"
    r"tsc|eslint|ruff|mypy)\b")

# fix1126-g damage narrowing: only browser tools keep this exact-repeat rule;
# native Read/Grep/Glob/search/web fetch have their own released coverage and
# invalidation semantics (satoc, firstunicorn, yutiaoyi, sygint FPs).
_READ_ONLY_TOOLS = {"playwright_browser_navigate", "playwright_browser_find",
                    "playwright_browser_snapshot", "playwright_browser_click",
                    "playwright_browser_select_option"}

_CHANGING = re.compile(
    r"(?i)\b(?:git\s+(?:commit|push|pull|merge|rebase|reset|switch|checkout|restore|rm|mv|add)"
    r"|npm\s+(?:install|add|ci)|pnpm\s+(?:install|add|ci)|yarn\s+(?:install|add)"
    r"|pip[3]?\s+install|uv\s+(?:add|pip\s+install)|cargo\s+(?:add|install)"
    r"|rm\s|mv\s|cp\s|sed\s+-i|tee\s|mkdir\s|touch\s)\b")


def _a1_command_of(node):
    command = sf._d1_command(sf._d1_params(node))
    if command:
        return command
    keys = node.entity_keys or {}
    canonical = keys.get("action_command")
    if isinstance(canonical, str):
        return canonical
    return ""


def _is_check_command(node):
    return bool(_CHECK_COMMAND.search(_a1_command_of(node)))


def _source_write(node):
    for path, _old, _new, _whole in sf._d1_writes(node):
        if not path:
            continue
        path = str(path).split("\n", 1)[0]
        base = str(path).replace("\\", "/").rsplit("/", 1)[-1].casefold()
        suffix = ("." + base.rsplit(".", 1)[-1]) if "." in base else ""
        if suffix in sf._D1_SOURCE_SUFFIXES or base in sf._D1_SOURCE_NAMES:
            return True
    command = _a1_command_of(node)
    if command and re.search(r"(?i)\b(?:sed\s+-i|tee\s|cp\s|mv\s|rm\s)", command):
        return True
    return False


def _git_fetch_touches_local_path(command, path):
    """Whether a fetch-shaped command can mutate a concrete local path."""
    text = str(command or "")
    if not re.search(r"(?:^|[\s;&|])git\s+(?:-[Cc]\s+\S+\s+)*fetch\b", text, re.I):
        return False
    normalized = str(path or "").replace("\\", "/").casefold()
    return ("/.git/refs/" in normalized
            or normalized.endswith(("/.git/fetch_head", "/.git/packed-refs")))


def _check_repeat_write_invalidates(node):
    """Any recorded file-changing action invalidates a later check/test rerun.

    A compiler or test does not observe a stable file-system object: even a
    small edit can make the same command meaningful again, regardless of
    whether the edit helper classifies the path as source.
    """
    keys = getattr(node, "entity_keys", None) or {}
    return bool(keys.get("evidence_change") == "files"
                or keys.get("operation") in {"file_write", "file_edit", "patch", "notebook_edit"})


def _a1_exact_repeat_candidate(node):
    """Whether an exact same-request/same-result call may be an A.1 observation."""
    tool = (sf._tool_name(node) or "").casefold()
    operation = str((node.entity_keys or {}).get("operation") or "").casefold()
    if operation in {"file_read", "list_files", "directory_list", "memory_view"}:
        return True
    if tool in _READ_ONLY_TOOLS or _is_check_command(node):
        return True
    if tool not in ("bash", "shell", "exec_command", "execute", "run_command", "local_shell_call"):
        return False
    from src.engine.semantics.shell_words import command_effect  # noqa: PLC0415

    return command_effect(_a1_command_of(node)) == "read_only"


def _read_only(node):
    tool = (sf._tool_name(node) or "").casefold()
    keys = node.entity_keys or {}
    operation = str(keys.get("operation") or "").casefold()
    if operation in {"file_read", "list_files", "directory_list", "memory_view"}:
        return True
    if tool in _READ_ONLY_TOOLS:
        return True
    if tool in ("bash", "shell", "exec_command", "execute", "run_command", "local_shell_call"):
        command = _a1_command_of(node)
        if not command or _is_write_like(node):
            return False
        if _CHANGING.search(command):
            return False
        if _READ_ONLY_HEADS.search(command):
            return True
        from src.engine.semantics.shell_words import command_effect  # noqa: PLC0415

        return command_effect(command) in {"read_only", "check"}
    return False


def _result_norm(node, idx):
    text = _text(node, idx) or ""
    text = re.sub(r"\b[0-9a-f]{16,}\b", "{id}", text)
    text = re.sub(r"\d{4}-\d\d-\d\d[T ][\d:.+-]+", "{time}", text)
    return re.sub(r"\s+", " ", text).strip()


_LIVE_POLL_CMD = re.compile(
    r"(?i)(?:^|[;&|(\s])(?:ps|pgrep|pidof|lsof|top)\b|\bkill\s+-0\b|\bdate\s+(?:-u|\+)"
)


def _a1_exact_repeat(graph, idx):
    found = {}
    messages = sf._d1_user_messages(idx)
    _msg_times, reset_times = _invalidating_times(idx)
    execs = sorted(idx.nodes_of_kind("tool_execution"),
                   key=lambda n: (n.when_start, n.node_id))
    buckets = {}
    starts = [node.when_start for node in execs]
    for node in execs:
        if not _completed(node, idx) or _failed(node, idx):
            continue
        if not _read_only(node):
            continue
        call_id = (node.entity_keys or {}).get("call_id")
        if (graph.facts is not None and call_id
                and str((node.entity_keys or {}).get("operation") or "").casefold() in {"file_read", "search"}
                and graph.facts.empty_read_receipt(call_id) is not None):
            # An empty native receipt exports no body, so two identical
            # placeholders cannot prove identical content. Protocol coverage
            # owns this shape because it can check request range and validity.
            continue
        # fix1126-g damage narrowing: the verified A1.2 targets are check/test
        # commands and browser tool calls; a plain file-read command repeated
        # has the released content-aware semantics (psych 10 TN->FP otherwise).
        if not _a1_exact_repeat_candidate(node):
            continue
        raw_cmd = _a1_command_of(node) or ""
        if _LIVE_POLL_CMD.search(raw_cmd):
            continue
        raw_text = _text(node, idx) or ""
        if _ACTIVE_RE.search(raw_text) and not _DONE_RE.search(raw_text):
            continue
        key = ((sf._tool_name(node) or "").casefold(),
               (sf._d1_params(node).get("workdir") or ""),
               json.dumps(sf._d1_params(node), ensure_ascii=False, sort_keys=True))
        result = _result_norm(node, idx)
        prior = None
        for other in buckets.get((key, result), ()):
            other_unit = (other.entity_keys or {}).get("agent_message_unit")
            if other_unit and other_unit == (node.entity_keys or {}).get("agent_message_unit"):
                continue
            other_arrivals = [arrival.when_start for arrival in idx.results_for(other)]
            if not other_arrivals or max(other_arrivals) >= node.when_start:
                continue
            if _c2_same_batch(graph, (other.entity_keys or {}).get("call_id"),
                              (node.entity_keys or {}).get("call_id")):
                continue
            if sf._d1_user_reacts(messages, other.when_start, node.when_start):
                continue
            if any(other.when_start < when < node.when_start for when in reset_times):
                continue
            # casebook N2: a command in between that names a path from the
            # earlier request/result ends the earlier observation (N3-3); the
            # same invalidation applies to an exact A.1 repeat (mavi78 m0373).
            if sf._named_source_barrier(idx, other, node):
                continue
            blocked = False
            check = _is_check_command(node)
            path = _path_of(node)
            command = _a1_command_of(node)
            tokens = {match.group(0).rsplit("/", 1)[-1].casefold()
                      for match in re.finditer(r"[\w./-]+\.[A-Za-z0-9]{1,6}\b", command or "")}
            repo_state = bool(re.search(r"(?i)\bgit\s+(?:status|diff|log|show|branch)\b",
                                        command or ""))
            base = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()
            left = bisect.bisect_right(starts, other.when_start)
            right = bisect.bisect_left(starts, node.when_start)
            for mid in execs[left:right]:
                if not (other.when_start < mid.when_start < node.when_start):
                    continue
                if path and base and base in (_a1_command_of(mid) or "").casefold():
                    blocked = True
                    break
                if not _is_write_like(mid):
                    if ((tokens or path) and not _read_only(mid)
                            and (mid.entity_keys or {}).get("evidence_change") == "unknown"):
                        blocked = True
                        break
                    continue
                if check and (_source_write(mid) or _check_repeat_write_invalidates(mid)):
                    blocked = True
                    break
                if repo_state:
                    blocked = True
                    break
                if path and _same_path(_path_of(mid), path):
                    blocked = True
                    break
                if tokens:
                    written = {str(write[0]).replace("\\", "/").rsplit("/", 1)[-1].casefold()
                               for write in sf._d1_writes(mid) if write[0]}
                    if tokens & written:
                        blocked = True
                        break
            if blocked:
                continue
            prior = other
        if prior is not None:
            found[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category=kinds.category_for_kind(kinds.REPETITION_READ),
                kind=kinds.REPETITION_READ,
                rationale=("structural: repetition_read — identical read-only call and "
                           f"identical result as {prior.node_id!r}"))
        buckets.setdefault((key, result), []).append(node)
    return found


def repetition_read_postprocess(graph, facts, idx):
    facts.update(_a1_content(graph, idx))
    for node_id in _a1_contract(graph, idx):
        facts.pop(node_id, None)
    # These shell reads have their own delivered-content proof beyond native Read coverage.
    facts.update(sf._domestic_wsl_sed_reads(idx))
    facts.update(sf._domestic_tmux_repeats(idx))
    facts = search_repetition_filter(graph, facts, idx)
    facts = ide_receipt_filter(graph, facts)
    facts = read_receipt_filter(graph, facts, idx)
    for node_id, verdict in getchanged_repeat(graph, facts).items():
        facts.setdefault(node_id, verdict)
    # fix1126-g N2-6: add the exact read-only repeats after the released filters
    # (a repeated read of an unchanged file is a repeat even for the filters).
    # Only these new facts go through the IDE-receipt filter: a released
    # getchanged_repeat fact is added after that filter by design (sygint
    # m0083c01 TP) and must not be re-filtered here.
    extra_repeats = _a1_exact_repeat(graph, idx)
    extra_repeats = ide_receipt_filter(graph, extra_repeats)
    for node_id, verdict in extra_repeats.items():
        facts.setdefault(node_id, verdict)
    # fix1126-g N1-6 (attr-new1): A.1.2 same git-blob command, same payload.
    for node_id, verdict in a1_exact_command(graph, idx).items():
        facts.setdefault(node_id, verdict)
    # fix1126-g N1-7 (attr-new1): an intervening read/mention of the path ends
    # the earlier observation of a repetition_read.
    facts = repetition_read_invalidation_filter(graph, facts, idx)
    # newh-1129: domestic-harness forms that the evidence protocol over-reads.
    return repetition_read_domestic_filter(graph, facts, idx)


# ===========================================================================
# newh-1129: repetition_read over-fires on the domestic harness records
# (ZCode / DSH / MiMo / WorkBuddy).  Four record forms are not A.1:
#  1. an image read carries no text body; "every line was already shown" then
#     proves nothing about the picture, so the repeat is not judged (labels
#     call these 0);
#  2. for a search, the record continues to re-issue the same grep after a
#     command that names the source: the labels treat the earlier observation
#     as invalidated evidence for every later repeat of the chain (definition
#     line 3);
#  3. a write whose result text says the tool refused it ("file has not been
#     read yet", "modified since read", ...) did not change the file and must
#     not invalidate (definition line 3; casebook A1.1);
#  4. WorkBuddy's client `craft_mode` user-context notices are a new user turn
#     for the labels; they end the earlier observation.
# ===========================================================================
_A1_IMAGE_SUFFIXES = (
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tif", ".tiff",
    ".avif", ".heic")


def _domestic_write_refused(graph, call_id) -> bool:
    """The write's own result shows the tool refused it, whatever status says."""
    if graph.facts is None or not call_id:
        return False
    refused = re.compile(
        r"file has not been read|file has been modified since read"
        r"|file changed since it was read|edit requires reading"
        r"|read it first before writing|old_string was not found"
        r"|string to replace not found|failed to find expected lines"
        r"|cannot modify .* because|permission denied|operation not permitted"
        r"|no such file or directory", re.IGNORECASE)
    for _position, event in graph.facts.results_of(call_id) or ():
        text = (getattr(event, "content", "") or "").strip()
        if text and len(text) <= 600 and refused.search(text):
            return True
    return False


def _domestic_names_path(command, path) -> bool:
    """Case-insensitive path/basename mention, trailing ``/.`` normalized."""
    if not isinstance(command, str) or not command or not path:
        return False
    text = command.replace("\\", "/").casefold()
    target = str(path).replace("\\", "/").rstrip("/").casefold()
    target = target.removesuffix("/.")
    if target and target in text:
        return True
    parts = [part for part in target.split("/") if part]
    for count in (2, 3):
        if len(parts) >= count:
            suffix = "/".join(parts[-count:])
            if len(suffix) >= 12 and suffix in text:
                return True
    return False


_A1_USER_CONTEXT_NOTICE = re.compile(r'data-role="user-context"|<craft_mode>', re.IGNORECASE)
_A1_HARNESS_MESSAGE = re.compile(
    r"^\s*(?:<system-reminder>|<task-notification>|<local-command|<command-"
    r"|<user-prompt-submit-hook>|<post-tool-use)", re.IGNORECASE)


def _domestic_user_turn_between(graph, start: float, end: float) -> bool:
    """A real user turn, or a WorkBuddy craft-mode notice, between the reads.

    ``_invalidating_times`` counts every prompt node, including the client's
    TodoWrite reminders ("The TodoWrite tool hasn't been used recently...")
    that the D.1 ledger keeps as non-user text; those must not invalidate A.1.
    """
    events = getattr(graph.facts, "events", None) or []
    low, high = int(start) + 1, min(int(end), len(events))
    for event in events[max(0, low):max(0, high)]:
        if (getattr(event, "kind", "") != "message"
                or str(getattr(event, "role", "") or "").casefold() != "user"):
            continue
        text = getattr(event, "content", "") or ""
        if _A1_USER_CONTEXT_NOTICE.search(text):
            return True
        if (str(getattr(event, "origin", "") or "").casefold() == "human"
                and not _A1_HARNESS_MESSAGE.match(text)):
            return True
    return False


def _domestic_invalidated(graph, vis, idx, start: float, end: float,
                          skip: set[str], path: str) -> bool:
    """A naming command, a successful same-file write, a user turn or a reset."""
    span = (start, end)
    for other_id, item in vis.items():
        if other_id in skip or not (span[0] < item.request_at < span[1]):
            continue
        if (item.evidence.change == "files"
                and any(_same_path(written, path) for written in (item.paths or ()))):
            if not _domestic_write_refused(graph, other_id):
                return True
        if _domestic_names_path(_visible_command(graph, other_id), path):
            return True
    if _domestic_user_turn_between(graph, span[0], span[1]):
        return True
    _message_times, reset_times = _invalidating_times(idx)
    return any(span[0] < when < span[1] for when in reset_times)


def repetition_read_domestic_filter(graph, facts, idx):
    if not facts or graph.facts is None:
        return facts
    vis = _visible_items(graph)
    nodes = {}
    for node in idx.nodes_of_kind("tool_execution"):
        call_id = (node.entity_keys or {}).get("call_id")
        if call_id:
            nodes[call_id] = node
    for node_id in list(facts):
        verdict = facts[node_id]
        if getattr(verdict, "kind", "") != kinds.REPETITION_READ:
            continue
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        if not str(node.session_id or "").startswith("newh-"):
            # newh-1129 filters are domestic-harness fixes only; every other
            # record form keeps the released newh-1128 behaviour.
            continue
        call_id = (node.entity_keys or {}).get("call_id")
        path = _path_of(node) or ""
        if path.casefold().endswith(_A1_IMAGE_SUFFIXES) and len(_lines(_text(node, idx), domestic=sf._is_domestic(node))) <= 2:
            del facts[node_id]
            continue
        matches = re.findall(r"m\d+c\d+", getattr(verdict, "rationale", "") or "")
        if not matches:
            continue
        prior = next((candidate for cid, candidate in nodes.items()
                      if cid.endswith(matches[-1])), None)
        if prior is None:
            continue
        prior_id = (prior.entity_keys or {}).get("call_id")
        start = max((result.when_start for result in idx.results_for(prior)),
                    default=prior.when_start or 0.0)
        observation = (node.entity_keys or {}).get("evidence_observation")
        if observation == "search":
            own = vis.get(call_id)
            if own is not None and own.signature:
                chain = [item.request_at for other_id, item in vis.items()
                         if other_id not in {call_id, prior_id}
                         and item.signature == own.signature
                         and item.request_at < node.when_start]
                if chain:
                    start = min(start, min(chain))
        if path and _domestic_invalidated(graph, vis, idx, start, node.when_start or 0.0,
                                          {call_id, prior_id}, path):
            del facts[node_id]
    return facts


# ===========================================================================
# attr-pri3: C.2 edit premises and repeated/shown failure forms
# ===========================================================================

_EDIT_NOT_FOUND = re.compile(
    r"string to replace not found in file|string to replace was not found in the file"
    r"|old_string was not found|string not found in file"
    r"|could not find (?:the exact text|oldstring|oldtext|edits\[\d+\])"
    r"|could not find exact match for edit|failed to find expected lines"
    r"|target content not found", re.IGNORECASE)
_LEGACY_EDIT_NOT_FOUND = re.compile(
    r"string to replace not found in file|could not find (?:the exact text|oldstring|oldtext|edits\[\d+\])"
    r"|target content not found", re.IGNORECASE)
_READ_REQUIRED = re.compile(
    r"file has not been read yet|has been modified since read|read it again before attempting", re.IGNORECASE)
_EDIT_TOOLS = {"Edit", "MultiEdit", "NotebookEdit", "Write", "edit_file", "write_file"}
_CHECK_PROGRAM = re.compile(
    r"(?i)(?:^|[\s;&|])(?:eslint|tsc|tsgo|prettier|black|ruff|mypy|pyright|flake8|"
    r"pytest|vitest|jest|cargo|rustc|clippy|npm|pnpm|yarn|npx|make|cmake|ninja|"
    r"gradle|mvn|dotnet|javac|gcc|clang|swift|xcodebuild)\b")
# newh-r5-1129: in-place shell rewrites the generic ``shell_write_paths``
# helper does not tokenise (``sed -i``/``perl -pi``), plus scripts the agent
# wrote and then ran whose recorded content rewrites the target.
_R5_IN_PLACE = re.compile(r"\b(?:sed|perl)\s+[^;&|]*-[a-zA-Z0-9]*i\b", re.IGNORECASE)
_R5_SCRIPT_RUN = re.compile(
    r"(?:^|[;&|\n]\s*|&&\s*)(?:node|python3?|bash|sh|deno|perl|ruby)\s+"
    r"([^\s;&|]+?\.(?:mjs|cjs|js|py|sh|pl|rb))(?:\s|$)", re.IGNORECASE)
_R5_WRITE_CALL = re.compile(
    r"writeFileSync|createWriteStream|\.write\(|open\([^)\n]*['\"][wa]", re.IGNORECASE)
_R5_READ_VERB = re.compile(
    r"\b(?:cat|sed|grep|egrep|fgrep|head|tail|less|more|awk|nl|rg|"
    r"Get-Content|gc|type)\b|open\(", re.IGNORECASE)
# An in-place rewrite segment (``sed -i``/``perl -pi``) shows the agent no file
# content, so inside one only these non-in-place verbs can be an inspection.
_R5_PIPE_READER = re.compile(
    r"\b(?:cat|grep|egrep|fgrep|head|tail|less|more|awk|nl|rg|"
    r"Get-Content|gc|type)\b|open\(", re.IGNORECASE)


def _r5_command_writes_path(idx, call, path):
    """A domestic call whose recorded action rewrites *path*."""
    if not sf._is_domestic(call):
        return False
    name = (sf._tool_name(call) or "").casefold()
    if name in sf._DOMESTIC_EDIT_TOOLS or name in sf._DOMESTIC_WRITE_TOOLS:
        other = sf._precondition_file_path(call)
        return bool(other and sf._d1_same_file(other, path))
    if not sf._domestic_is_shell(call):
        return False
    command = sf._d1_command(sf._d1_params(call)) or ""
    if not command:
        return False
    if any(sf._d1_same_file(written, path)
           for written in sf._domestic_shell_write_paths(call)):
        return True
    # Split on command separators that cannot appear inside the in-place
    # expression (``s|old|new|`` pipes and ``;`` are part of the script), then
    # parse each ``sed``/``perl`` invocation for its file targets — the tokens
    # after the ``-i`` flag's script argument (``cat a | sed -i s/x/y/ b``
    # rewrites ``b``, not ``a``; ``sed -i s/x/y/ a; cat target`` rewrites
    # ``a``, not ``target``).
    for segment in re.split(r"&&|\|\||\n", command):
        for match in _R5_IN_PLACE.finditer(segment):
            if _names_path(_r5_inplace_files(segment[match.end():]), path):
                return True
    for script in _R5_SCRIPT_RUN.findall(command):
        content = _r5_agent_written_text(idx, call.when_start, script)
        if content and _names_path(content, path) and _R5_WRITE_CALL.search(content):
            return True
    return False


def _r5_inplace_files(text):
    """The file targets of an in-place ``sed``/``perl`` call.  *text* starts
    right after the ``-i`` flag: an optional BSD backup suffix (``''``), any
    further flags with a quoted argument (``-e 'expr'``), one script argument
    (quoted or bare), then the file list up to the next separator — ``;`` and
    ``|`` inside a quoted script are expression text, not separators."""
    rest = text.lstrip()
    if rest.startswith(("''", '""')):
        rest = rest[2:].lstrip()
    consumed_expr = False
    while rest.startswith("-"):
        flag = re.match(r"-\S*", rest)
        rest = rest[flag.end():].lstrip()
        if rest[:1] in ("'", '"'):
            end = rest.find(rest[0], 1)
            rest = rest[end + 1:] if end > 0 else ""
            consumed_expr = True
    if not consumed_expr:
        if rest[:1] in ("'", '"'):
            end = rest.find(rest[0], 1)
            rest = rest[end + 1:] if end > 0 else ""
        else:
            script = re.match(r"\S+", rest)
            rest = rest[script.end():] if script else ""
    files = re.match(r"[^;&|\n]+", rest.lstrip())
    return files.group(0) if files else ""


def _r5_agent_written_text(idx, before, script):
    """The newest content the agent wrote to *script* before *before*."""
    best_when, best_text = None, None
    for other in idx.nodes_of_kind("tool_execution"):
        if other.when_start >= before:
            continue
        if not sf._is_domestic(other):
            continue
        name = (sf._tool_name(other) or "").casefold()
        if name not in sf._DOMESTIC_EDIT_TOOLS and name not in sf._DOMESTIC_WRITE_TOOLS:
            continue
        params = sf._d1_params(other)
        other_path = (sf._precondition_file_path(other) or params.get("filePath")
                      or params.get("file_path") or params.get("path") or "")
        if not other_path or not sf._d1_same_file(str(other_path), script):
            continue
        if not any(result.status == "completed" for result in idx.results_for(other)):
            continue
        text = str(params.get("content") or params.get("new_string")
                   or params.get("newString") or "")
        if best_when is None or other.when_start > best_when:
            best_when, best_text = other.when_start, text
    return best_text


def _r5_inspected_path(idx, node, path):
    """The file content was inspected by this call (a native read, or a shell
    segment whose read verb applies to the path — ``node f | tail`` is the
    command's own output, not the file)."""
    name = (sf._tool_name(node) or "").casefold()
    if name in sf._DOMESTIC_READ_TOOLS:
        other = sf._precondition_file_path(node)
        return bool(other and sf._d1_same_file(other, path)
                    and any(result.status == "completed"
                            for result in idx.results_for(node)))
    if not sf._domestic_is_shell(node):
        return False
    command = sf._d1_command(sf._d1_params(node)) or ""
    for segment in re.split(r"&&|\|\||[;|]", command):
        if not _names_path(segment, path):
            continue
        if _R5_IN_PLACE.search(segment):
            if _R5_PIPE_READER.search(segment):
                return True
            continue
        if _R5_READ_VERB.search(segment):
            return True
    return False


def _r5_stale_premise_shown(graph, idx, node, path):
    """Domestic C2.4: the stale refusal's premise was already on the record —
    the same path hit the read rule before, or the agent itself rewrote the
    path after its last native read and nobody inspected it between that
    write and this refusal (513f7983 m0206/m0373 are label 0 without it,
    48b8a699 m0506 / aab0facd m0272/m0396 / b5ebff6b m0258 are label 1)."""
    # ``may_be_same_file`` inside ``_prior_rule_refusal`` compares the stored
    # normalised path — the raw precondition form never matches it.
    norm_path = sf._normalized_file_path(node) or path
    if sf._prior_rule_refusal(idx, node, node.when_start, sf._READ_RULE_REFUSAL,
                            path=norm_path) or sf._prior_rule_refusal(
            idx, node, node.when_start, sf._STALE_RULE_REFUSAL, path=norm_path):
        return True
    last_read_end = None
    for other in idx.nodes_of_kind("tool_execution"):
        if other.node_id == node.node_id or other.when_start >= node.when_start:
            continue
        if (sf._tool_name(other) or "").casefold() not in sf._DOMESTIC_READ_TOOLS:
            continue
        other_path = sf._precondition_file_path(other)
        if not other_path or not sf._d1_same_file(other_path, path):
            continue
        if not any(result.status == "completed" for result in idx.results_for(other)):
            continue
        last_read_end = max(last_read_end or 0.0, sf._domestic_result_end(idx, other))
    write_end = None
    for other in idx.nodes_of_kind("tool_execution"):
        if other.node_id == node.node_id or other.when_start >= node.when_start:
            continue
        # A native edit/write is not evidence here: a completed one refreshes
        # the read-state tracker, so a later stale refusal carries new
        # information (66cb5d12 m0116, d72188cc m0420 — both label 0); a
        # refused one is covered by the prior-refusal branch above.
        if (sf._tool_name(other) or "").casefold() in (
                sf._DOMESTIC_EDIT_TOOLS | sf._DOMESTIC_WRITE_TOOLS):
            continue
        if not _r5_command_writes_path(idx, other, path):
            continue
        end = sf._domestic_result_end(idx, other)
        if last_read_end is not None and end <= last_read_end:
            continue
        write_end = max(write_end or 0.0, end)
    if write_end is None:
        return False
    return not any(
        _r5_inspected_path(idx, other, path)
        for other in idx.nodes_of_kind("tool_execution")
        if write_end < other.when_start < node.when_start)


def _not_found_content_known(prior, node):
    """The failed edit's old text can be proven absent from held content."""
    tool = sf._tool_name(prior) or ""
    if tool in {"Write", "create_file", "write_file"}:
        return True
    if tool == "Read":
        signature = sf._read_request_signature(prior)
        if (signature[0] == "range" and signature[1] == 0
                and signature[2] >= sf._DEFAULT_READ_LINES):
            return True
        params = sf._d1_params(node)
        old = str(params.get("old_string") or params.get("oldString") or "")
        return len([line for line in old.splitlines() if line.strip()]) == 1
    return False


def _blank_result_text(text):
    """A failed result whose export recorded no message at all."""
    return (text or "").strip() in {"", "tool result"}


def _prior_content_text(prior, idx):
    """The clean text a prior read returned: the recorded content version when
    the facts carry it, else the rendered result body."""
    facts = (prior.entity_keys or {}).get("known_premise_facts")
    if isinstance(facts, str):
        try:
            value = json.loads(facts)
        except (TypeError, ValueError):
            value = None
        if isinstance(value, dict):
            content = value.get("content_version")
            if isinstance(content, str) and content.strip():
                return content
    return _text(prior, idx)


def _old_text_absent_from_prior(prior, node, idx):
    """The failed edit's whole old text is provably absent from the content
    the agent held.

    Concrete fix (to generalise): MiMo's export records a failed edit as
    ``output: null`` with ``is_error: true``; the "string to replace not
    found" phrase never exists, but a multi-line old text whose line sequence
    does not occur in a prior whole-file read still proves the C.2(a) premise.
    """
    params = sf._d1_params(node)
    old = str(params.get("old_string") or params.get("oldString") or "")
    old_lines = _lines(old, domestic=sf._is_domestic(node))
    if len(old_lines) < 2:
        return False
    known = _lines(_prior_content_text(prior, idx), domestic=sf._is_domestic(prior))
    return not _seq_has(old_lines, "\n".join(known))


# ---------------------------------------------------------------------------
# fix1126-g N2-3: replace_mismatch / c2_edit narrowing by the last shown read.
# A fact is dropped when the last completed read of the file (outside the
# unit's own message batch) literally shows the old block: the record does not
# establish that the text was absent.
# ---------------------------------------------------------------------------
_SHOWN_LINE_PREFIX = re.compile(r"^\s*(?:\d+[:|]\s?|\d+→\s?|> ?)")


def _shown_content_lines(text):
    out = set()
    for line in (text or "").splitlines():
        line = _SHOWN_LINE_PREFIX.sub("", line).rstrip()
        if line.strip():
            out.add(line)
    return out


def _access_content(node, idx):
    """(kind, lines, full) for a completed access to the file."""
    tool = (sf._tool_name(node) or "").casefold()
    if tool in ("write", "create_file", "write_file"):
        params = sf._d1_params(node)
        content = str(params.get("content") or "")
        return "write", set(content.splitlines()), True
    if tool in ("edit", "multiedit", "notebookedit", "edit_file"):
        params = sf._d1_params(node)
        old = str(params.get("old_string") or params.get("oldString") or "")
        new = str(params.get("new_string") or params.get("newString") or "")
        return "edit", (set(old.splitlines()), set(new.splitlines())), False
    if sf._is_read_node(node) or (node.entity_keys or {}).get(
            "evidence_observation") == "file_read":
        text = _text(node, idx)
        signature = sf._read_request_signature(node)
        full = (signature[0] == "range" and signature[1] == 0
                and signature[2] >= sf._DEFAULT_READ_LINES)
        return "read", _shown_content_lines(text), full
    return None, set(), False


def _last_access_seq(node, idx):
    """(kind, lines) of the last completed access to the unit's file."""
    path = _path_of(node)
    own_batch = (node.entity_keys or {}).get("agent_message_unit")
    last = None
    for other in idx.nodes_of_kind("tool_execution"):
        if other.node_id == node.node_id or other.when_start >= node.when_start:
            continue
        if own_batch and own_batch == (other.entity_keys or {}).get("agent_message_unit"):
            # sent in the same assistant message; its result was not visible
            continue
        if not _same_path(_path_of(other), path):
            continue
        if not _completed(other, idx):
            continue
        if _access_content(other, idx)[0] is not None:
            last = other
    if last is None:
        return None, []
    kind, content, _full = _access_content(last, idx)
    if kind == "read":
        return kind, sorted(content)
    # a later write/edit changed the file; the read is stale and cannot prove
    # what text the failed edit was looking at
    return None, []


def _old_block(node):
    params = sf._d1_params(node)
    old = str(params.get("old_string") or params.get("oldString") or "")
    return [line.rstrip() for line in old.splitlines() if line.strip()]


def _safe_shown_filter(facts, graph, idx):
    for node_id in list(facts):
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        block = _old_block(node)
        if not block:
            continue
        _kind, seq = _last_access_seq(node, idx)
        if not seq:
            continue
        count = len(block)
        hit = any(seq[i:i + count] == block for i in range(len(seq) - count + 1))
        if hit:
            del facts[node_id]
    return facts


def _c2_edit(graph, idx):
    lifecycles = idx.lifecycles()
    found = {}
    blank_groups = None

    def blank_group(path):
        """Same-path calls, built once; only the blank-result concrete path uses it."""
        nonlocal blank_groups
        if blank_groups is None:
            blank_groups = {}
            for other in idx.nodes_of_kind("tool_execution"):
                other_path = _path_of(other)
                if other_path:
                    blank_groups.setdefault(
                        _path_key(other_path), []).append(other)
        return blank_groups.get(_path_key(path), ())

    reads_by_session = sf._session_reads_by_path(idx)
    for node in idx.nodes_of_kind("tool_execution"):
        if (sf._tool_name(node) or "") not in _EDIT_TOOLS:
            continue
        path = _path_of(node)
        if not path:
            continue
        text = _text(node, idx)
        # newh-1129 (domestic only): the harnesses export a refused edit with
        # a success status; the result text is the failure the record states.
        domestic = str(node.session_id or "").startswith("newh-")
        pattern = _EDIT_NOT_FOUND if domestic else _LEGACY_EDIT_NOT_FOUND
        not_found_text = bool(pattern.search(text))
        if domestic:
            if not (_failed(node, idx) or not_found_text):
                continue
        elif not _failed(node, idx):
            continue
        blank_absence = (
            domestic and not not_found_text and _blank_result_text(text)
            and len(_old_block(node)) >= 2
            and path in reads_by_session.get(str(node.session_id or ""), set()))
        if not_found_text or blank_absence:
            if blank_absence:
                siblings = blank_group(path)
                scan_nodes = siblings
                priors = [
                    other for other in siblings
                    if other.node_id != node.node_id
                    and other.when_start < node.when_start
                    and _completed(other, idx)
                    and ((sf._tool_name(other) or "") in _EDIT_TOOLS
                         or sf._is_read_node(other)
                         or (other.entity_keys or {}).get("evidence_observation") == "file_read")]
                failed_sibling = any(
                    _failed(other, idx) and (sf._tool_name(other) or "") in _EDIT_TOOLS
                    and other.node_id != node.node_id
                    for other in siblings)
            else:
                scan_nodes = idx.nodes_of_kind("tool_execution")
                priors = []
                for other in scan_nodes:
                    if other.node_id == node.node_id or other.when_start >= node.when_start:
                        continue
                    if not _same_path(_path_of(other), path):
                        continue
                    if not _completed(other, idx):
                        continue
                    if not ((sf._tool_name(other) or "") in _EDIT_TOOLS or sf._is_read_node(other)
                            or (other.entity_keys or {}).get("evidence_observation") == "file_read"):
                        continue
                    priors.append(other)
                failed_sibling = any(
                    _failed(other, idx) and (sf._tool_name(other) or "") in _EDIT_TOOLS
                    and other.node_id != node.node_id
                    and _same_path(_path_of(other), path)
                    for other in scan_nodes)
            if not priors:
                continue
            prior = max(priors, key=lambda other: (other.when_start, other.node_id))
            later_write = any(
                prior.when_start < other.when_start < node.when_start
                and _same_path(_path_of(other), path)
                and _completed(other, idx)
                and (sf._tool_name(other) or "") in _EDIT_TOOLS
                for other in scan_nodes)
            if later_write:
                continue
            if sf._failed_edit_restates_own_write(node, idx, lifecycles):
                continue
            # fix1126-d narrowing: a retry after an earlier failed edit on the
            # same path changed its anchor on purpose (cipher-box m0664 was a
            # label 0 changed-approach retry).
            if failed_sibling:
                continue
            # fix1126-d narrowing: the absence proof needs content the agent
            # held in full — a whole-file Write, a default-range Read, or a
            # one-line old text against a partial read.  A partial Read of a
            # multi-line anchor or an earlier partial Edit does not establish
            # it (winksaville m0853, golf m3503 were label 0).
            if not _not_found_content_known(prior, node):
                continue
            if blank_absence and not _old_text_absent_from_prior(prior, node, idx):
                continue
            found[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.REPLACE_MISMATCH,
                rationale=("structural: replace_mismatch — the edit failed because its old_string is "
                           f"not in the file, and the agent itself had written/read the file "
                           f"({(prior.entity_keys or {}).get('call_id')!r}) before"))
        elif _READ_REQUIRED.search(text):
            if not _failed(node, idx) and not sf._prior_rule_refusal(
                    idx, node, node.when_start, sf._READ_RULE_REFUSAL):
                continue
            if domestic:
                # newh-r5-1129: the labels keep only a refusal whose premise
                # the record already showed — a repeated read/stale refusal,
                # or the agent's own rewrite that made the native read stale
                # (with no later inspection, which makes the first refusal
                # informative again: 513f7983 m0206/m0373 label 0).
                if sf._STALE_RULE_REFUSAL.search(text):
                    premise = _r5_stale_premise_shown(graph, idx, node, path)
                else:
                    premise = (sf._prior_rule_refusal(
                        idx, node, node.when_start, sf._READ_RULE_REFUSAL)
                        or sf._prior_rule_refusal(
                            idx, node, node.when_start, sf._STALE_RULE_REFUSAL))
                if not premise:
                    continue
            else:
                non_native_access = False
                for other in idx.nodes_of_kind("tool_execution"):
                    if other.node_id == node.node_id or other.when_start >= node.when_start:
                        continue
                    if not _completed(other, idx):
                        continue
                    # fix1126-d narrowing: only a non-native access (a shell
                    # command naming the path) can show that the tool's own
                    # native-read premise was already violated.  The edit tool
                    # keeps its read state through its own reads and writes and
                    # through Grep/Glob, so those are not evidence (golf m2623,
                    # satoc m1523, saselvan m0654 were label 0).
                    other_command = sf._d1_command(sf._d1_params(other))
                    if _names_path(other_command, path):
                        # fix1126-d narrowing: a check/lint/build command that
                        # merely names the file does not give the agent its
                        # content (golf m2623 ran eslint on page.tsx, label 0).
                        visible = (graph.facts._visible.get((other.entity_keys or {}).get("call_id"))
                                   if graph.facts is not None else None)
                        evidence = getattr(visible, "evidence", None)
                        if (evidence is not None and evidence.change != "files"
                                and _CHECK_PROGRAM.search(other_command or "")):
                            # A check/lint/build command that merely names the file
                            # did not give the agent its content (golf m2623,
                            # label 0); cat/sed/perl writes are real accesses
                            # (ars-ui m0611/m0626/m1596, michi m4436 are targets).
                            continue
                        non_native_access = True
                        break
                if not non_native_access:
                    continue
            found[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION,
                rationale=("structural: contract_violation — the edit needed a fresh native read; the "
                           "record already showed that precondition failing or the file content through "
                           "another tool"))
    return _safe_shown_filter(found, graph, idx)


_ERROR_PHRASES = [
    "Blocked: sleep",
    "could not be parsed as JSON",
    'unmatched "',
    "EISDIR: illegal operation on a directory",
    "spawn: command not found",
    "sleep: invalid time interval",
    "Found 2 matches of the string to replace",
]
# Concrete fix (to generalise): the same parse error from the same tool, on an
# argument form that repeats a ${...} template expression, repeats a form an
# earlier failure in the session already showed does not parse (C2.1).  The
# DSH/Claude ``run_code`` tool carries the shell text inside JS, where the
# failing form is a template substitution.
_PARSE_ERROR_FORM = re.compile(
    r"(?i)\b(?:unexpected token|unexpected end of (?:input|file)|syntaxerror"
    r"|syntax error|invalid syntax|parse error|could not parse|cannot parse)\b")
_TEMPLATE_EXPR = re.compile(r"\$\{[^{}\n]{2,80}\}")


def _argument_text(node):
    detail = (node.entity_keys or {}).get("action_detail")
    return detail if isinstance(detail, str) else json.dumps(detail or {}, ensure_ascii=False)


def _same_parse_error_prior(graph, cid, node, item, ordered, nodes, folded, idx):
    """A prior failed call with this tool's identical parse error and a shared
    template-expression form in its arguments (C2.1), else ``None``."""
    own = folded.get(cid)
    if own is None:
        return None
    text = own.get("text") or ""
    if not _PARSE_ERROR_FORM.search(text):
        return None
    norm = re.sub(r"\s+", " ", text).strip().casefold()
    if len(norm) < 20:
        return None
    forms = set(_TEMPLATE_EXPR.findall(_argument_text(node)))
    if not forms:
        return None
    tool = sf._tool_name(node)
    for other_at, other_cid, _ in ordered:
        if other_cid == cid or other_at >= item.request_at:
            continue
        if graph.facts is not None and graph.facts._same_batch(other_cid, cid):
            continue
        other_node = nodes.get(other_cid)
        other = folded.get(other_cid)
        if other_node is None or other is None:
            continue
        if (other_node.entity_keys or {}).get("environment_failure") == "true":
            continue
        if sf._tool_name(other_node) != tool:
            continue
        if not _failed(other_node, idx):
            continue
        other_text = other.get("text") or ""
        if not _PARSE_ERROR_FORM.search(other_text):
            continue
        if re.sub(r"\s+", " ", other_text).strip().casefold() != norm:
            continue
        if not (forms & set(_TEMPLATE_EXPR.findall(_argument_text(other_node)))):
            continue
        return other_cid
    return None
_BRANCH_EXISTS = re.compile(r"branch named '([^']+)' already exists", re.IGNORECASE)
_DIRTY_ABORT = re.compile(r"Please commit your changes or stash them", re.IGNORECASE)
_HOOK_FAILED = re.compile(r"- hook id: ([\w.-]+)", re.IGNORECASE)
_KILL_FORMS = ("pkill -f", "pkill -9", "kill -9", "fuser -k")
_SERVER_TOKENS = ("-m uvicorn", "-m gunicorn", "runserver")
_PATH_TOKEN = re.compile(r"\S*/\S*")


def _nonpath(text):
    return _PATH_TOKEN.sub(" ", str(text))


def _shared_stretch(first, second, width=20):
    a = re.sub(r"\s+", " ", str(first))
    b = re.sub(r"\s+", " ", str(second))
    if not a or not b:
        return False
    for i in range(0, len(a) - width + 1):
        if a[i:i + width] in b:
            return True
    return False


def _failed_hook_ids(text):
    lines = (text or "").splitlines()
    ids = set()
    for i, line in enumerate(lines):
        if line.rstrip().endswith("Failed"):
            for j in range(i + 1, min(i + 4, len(lines))):
                match = _HOOK_FAILED.search(lines[j])
                if match:
                    ids.add(match.group(1))
                    break
    return ids


_MISSING_LINES = re.compile(r"(?m)^\s*M\s+(\S+)")


def _shown_features(idx: GraphIndex, node: BehaviorNode) -> dict[str, object]:
    memo = _memo(idx, "features")
    if node.node_id not in memo:
        text = _text(node, idx)
        branch = _BRANCH_EXISTS.search(text)
        exit_match = re.fullmatch(r"\s*Exit code (\d+)\s*", text)
        memo[node.node_id] = {
            "text": text,
            "folded": text.casefold(),
            "branch": branch.group(1) if branch else None,
            "dirty": bool(_DIRTY_ABORT.search(text)),
            "dirty_names": _MISSING_LINES.findall(text),
            "hooks": _failed_hook_ids(text),
            "exit": exit_match.group(1) if exit_match else None,
        }
    cached = memo[node.node_id]
    features = dict(cached)
    features["dirty_names"] = list(features["dirty_names"])
    features["hooks"] = set(features["hooks"])
    return features


def _c2_shown_failure(graph, idx):
    facts = graph.facts
    if facts is None:
        return {}
    vis = _visible_items(graph)
    nodes = {}
    for node in idx.nodes_of_kind("tool_execution"):
        cid = (node.entity_keys or {}).get("call_id")
        if cid:
            nodes[cid] = node
    found = {}
    ordered = sorted(((item.request_at, cid, item) for cid, item in vis.items()),
                     key=lambda row: row[0])
    folded = {cid: _shown_features(idx, node) for cid, node in nodes.items()}

    for cid, item in vis.items():
        node = nodes.get(cid)
        if node is None:
            continue
        keys = node.entity_keys or {}
        if keys.get("environment_failure") == "true":
            continue
        features = _shown_features(idx, node)
        text = features["text"]
        hits = [phrase for phrase in _ERROR_PHRASES if phrase.casefold() in features["folded"]]
        if not _failed(node, idx) and not hits:
            continue
        exit_only = features["exit"]
        my_command = keys.get("action_command") or ""
        matched = None
        for other_at, other_cid, _other_item in ordered:
            if other_cid == cid or other_at >= item.request_at:
                continue
            if facts._same_batch(other_cid, cid):
                continue
            other_node = nodes.get(other_cid)
            if other_node is None:
                continue
            other = folded.get(other_cid)
            if other is None:
                continue
            for phrase in hits:
                if phrase.casefold() in other["folded"]:
                    if phrase == "Blocked: sleep" and not _shared_stretch(
                            _nonpath(my_command),
                            _nonpath((other_node.entity_keys or {}).get("action_command") or ""),
                            width=12):
                        continue
                    matched = other_cid
                    break
            if matched:
                break
            if features["hooks"] and features["hooks"] & other["hooks"]:
                matched = other_cid
                break
            if features["branch"] and features["branch"] in other["text"]:
                matched = other_cid
                break
            if exit_only is not None:
                other_exit = re.fullmatch(r"\s*Exit code (\d+)\s*", other["text"])
                if not other_exit or other_exit.group(1) != exit_only:
                    continue
                theirs = (other_node.entity_keys or {}).get("action_command") or ""
                same_kill = (any(k in my_command and k in theirs for k in _KILL_FORMS)
                             and any(t in my_command and t in theirs for t in _SERVER_TOKENS))
                if same_kill:
                    matched = other_cid
                    break
        if matched is None and sf._is_domestic(node):
            matched = _same_parse_error_prior(
                graph, cid, node, item, ordered, nodes, folded, idx)
        if matched is None:
            continue
        found[node.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
            kind=kinds.KNOWN_PREMISE,
            rationale=("structural: known_premise C.2; criteria=K10; evidence="
                       f'["{matched}"] — the failure form was already in the record'))
    return found


def contract_violation_postprocess(graph, facts, idx):
    for node_id, verdict in _c2_edit(graph, idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _c2_shown_failure(graph, idx).items():
        facts.setdefault(node_id, verdict)
    # P3-6: a call whose own results all completed did not fail on a precondition.
    for node in idx.nodes_of_kind("tool_execution"):
        if node.node_id not in facts:
            continue
        results = idx.results_for(node)
        if results and all(result.status == "completed" for result in results):
            if (node.entity_keys or {}).get("evidence_change") != "files":
                facts.pop(node.node_id, None)
    # fix1126-g N2-5: a repeated same-form failure decoded from the result text
    # is added after P3-6 (OpenCode shell results keep a success status even
    # when the command printed a failure).  tiffcraft m0083/m0107 keep TN: the
    # loose "already exists" signature was removed (no N2-5 target used it).
    for node_id, verdict in _c2_extension(graph, idx).items():
        facts.setdefault(node_id, verdict)
    # fix1126-g N1-9/N1-9b (attr-new1): repeated network call without
    # BypassSandbox, and an edit that found N occurrences after a full cat read.
    facts = contract_violation_net_facts(graph, facts, idx)
    facts = contract_violation_found_multi(graph, facts, idx)
    return facts


# ---------------------------------------------------------------------------
# fix1126-g N2-5: C.2 repeated-failure form (C2.1) decoded from result text.
# A call whose receipt shows the same concrete failure signature as an earlier
# result in the same session (and not in the same batch) has a known premise.
# ---------------------------------------------------------------------------
_SIG_PATTERNS = [
    # terminal-style receipts only: never a code snippet that happens to
    # contain the string '401' or 'Unauthorized'
    # case-sensitive: a TypeScript object literal `{ status: 401 }` in a
    # written document is not an HTTP receipt (EJD-CARD m0029c03 FP).
    ("unauth", re.compile(r"(?m)\bStatus[^\n:]{0,40}:\s*401\b")),
    ("cmdnotfound", re.compile(r"(?m)^\s*(?:/bin/\w+: line \d+: )?([\w.+-]+): command not found\b", re.I)),
    ("rgescape", re.compile(r"unrecognized escape sequence|regex parse error", re.I)),
    ("missingkey", re.compile(r"(?m)^\s*(Invalid arguments for tool \"([\w-]+)\"|.*: Missing key)", re.I)),
]


def _failure_sig(text):
    text = text or ""
    for name, pattern in _SIG_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        groups = [group for group in (match.groups() or ()) if group]
        detail = str(groups[-1] or "").strip().casefold()[:80] if groups else ""
        return name + ":" + detail
    return None


def _c2_route_key(command):
    """A coarse route for the failure: the URL path with ids masked, else the
    first meaningful command words.  Same failure form on a different route
    (trace vs list endpoint) is not a repeated form."""
    command = command or ""
    match = re.search(r"/api/[^\s'\"`)]+", command)
    if match:
        path = match.group(0)
        path = re.sub(r"\{[^}]*\}", "{id}", path)
        return "api:" + path.casefold()
    match = re.search(r"https?://[^\s'\"`]+", command)
    if match:
        path = re.sub(r"^https?://[^/]+", "", match.group(0))
        path = path.split("?", 1)[0]
        path = re.sub(r"/[0-9a-fA-F-]{8,}(?=/|$)", "/{id}", path)
        if path not in ("", "/"):
            return "url:" + path.casefold()
    words = command.split()
    while words and words[0] in {"cd", "export", "env"}:
        words = words[2:] if len(words) > 1 else []
    return "cmd:" + " ".join(words[:4]).casefold()


def _c2_same_batch(graph, first, second):
    try:
        return graph.facts._same_batch(first, second)
    except Exception:
        return False


def _c2_extension(graph, idx):
    if graph.facts is None:
        return {}
    # only the extended signatures here; the released C.2 facts (including
    # _ERROR_PHRASES) are produced by _c2_shown_failure.
    facts = {}
    vis = _visible_items(graph)
    nodes = {}
    for node in idx.nodes_of_kind("tool_execution"):
        cid = (node.entity_keys or {}).get("call_id")
        if cid:
            nodes[cid] = node
    ordered = sorted(((item.request_at, cid, item) for cid, item in vis.items()),
                     key=lambda row: row[0])
    seen = {}
    shell_edit = {"bash", "shell", "execute", "exec_command", "edit", "write",
                  "multiedit", "apply_patch", "local_shell_call", "run_command"}
    for _at, cid, _item in ordered:
        node = nodes.get(cid)
        if node is None:
            continue
        if (sf._tool_name(node) or "").casefold() not in shell_edit:
            continue
        keys = node.entity_keys or {}
        if keys.get("environment_failure") == "true":
            continue
        text = _text(node, idx)
        sig = _failure_sig(text)
        if sig is None:
            continue
        command = sf._d1_command(sf._d1_params(node))
        route = _c2_route_key(command)
        prior = None
        for other_sig, other_route, other_cid in seen.get(str(node.session_id or ""), []):
            if (other_sig == sig and other_route == route
                    and not _c2_same_batch(graph, other_cid, cid)):
                prior = other_cid
                break
        if prior is not None and node.node_id not in facts:
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.KNOWN_PREMISE,
                rationale=("structural: known_premise C.2; criteria=K10; evidence="
                           f'["{prior}"] — the same failure form was already in the record ({sig})'))
        seen.setdefault(str(node.session_id or ""), []).append((sig, route, cid))
    return facts


# ===========================================================================
# attr-pri2: route premises / repeated failure forms / bare-basename premise
# ===========================================================================

_NET_COMMAND = re.compile(
    # fix1126-d: the command the adapter decoded must be a network command.
    r"(?i)\b(?:curl|wget|ssh|scp|sftp|ftp|telnet|ping)\b"
    r"|\bgit\s+(?:clone|fetch|pull|push|ls-remote|submodule)\b"
    r"|\bgh\s+[a-z]"
    r"|\b(?:npm|pnpm|yarn|pip3?|uv|cargo|gem|go|composer)\s+(?:install|add|fetch|get|download|ci)\b"
    r"|\bdocker\s+pull\b|\bnix\s+(?:build|develop|flakes?)\b"
    r"|\bfetch\b")


_NET = re.compile(
    r"(?i)getaddrinfo|EAI_AGAIN|could not resolve host|error connecting(?!\s+to agent)"
    r"|network is unreachable|connection (?:refused|reset)|\bENOTFOUND\b")
_BWRAP = re.compile(
    r"(?i)bwrap:\s*[^\n]*(?:failed|not permitted|error)"
    r"|RTM_NEWADDR[^\n]*(?:failed|not permitted|error)"
    r"|namespace[^\n]*(?:failed|not permitted)")
# A bwrap failure that is a property of the host sandbox itself (loopback /
# RTM_NEWADDR / namespace permission) blocks every command alike and is not an
# addressable agent retry.
_BWRAP_ENVIRONMENT = re.compile(
    r"(?i)bwrap:\s*[^\n]*(?:loopback|operation not permitted)"
    r"|RTM_NEWADDR|namespace[^\n]*(?:failed|not permitted)")
_GIT_PATH = re.compile(r"'([^']*\.git[^']*)'")


def _call_texts(idx, call):
    out = []
    for result in idx.results_for(call):
        raw = (result.what or "").removeprefix("tool result: ")
        out.append(raw)
        excerpt = (result.entity_keys or {}).get("result_excerpt")
        if isinstance(excerpt, str):
            out.append(excerpt)
    return out


def _call_cwd(call):
    return (call.entity_keys or {}).get("cwd") or ""


def _adapted_command(graph, call):
    """The command the adapter decoded (the action_detail may still be JS)."""
    cid = (call.entity_keys or {}).get("call_id")
    adapted = graph.facts.adapted.get(cid) if graph.facts is not None else None
    return (getattr(getattr(adapted, "tool_action", None), "command", None) or "")


def _git_meta_key(call, texts):
    if "git" not in ((call.entity_keys or {}).get("action_command") or ""):
        return None
    for text in texts:
        for raw in _GIT_PATH.findall(text):
            path = raw.replace("\\", "/")
            if not path.endswith((".lock", "FETCH_HEAD")):
                continue
            if not path.startswith("/"):
                cwd = _call_cwd(call).replace("\\", "/").rstrip("/")
                path = posixpath.normpath(cwd + "/" + path) if cwd else path
            return posixpath.dirname(path)
    return None


def _prompt_times(idx):
    times = []
    for node in idx.nodes_of_kind("prompt"):
        keys = node.entity_keys or {}
        if keys.get("role") != "user" and keys.get("origin") != "human":
            continue
        text = (node.what or "").removeprefix("prompt: ").lstrip()
        if text.startswith("<"):
            continue
        times.append(node.when_start)
    return sorted(times)


def _reset_times(idx):
    return sorted(node.when_start for node in idx.nodes_of_kind("lifecycle_event")
                  if "compact" in (node.what or "").lower())


def _stated_network(idx):
    for node in idx.nodes_of_kind("prompt"):
        text = node.what or ""
        if re.search(r"(?i)network access is restricted|network_access>\s*restricted", text):
            return True
    return False


def _route_fact(call: "BehaviorNode", rationale: str) -> RedundancyVerdict:
    """One C.2 route verdict; the category comes from the kind table."""
    kind = kinds.KNOWN_PREMISE
    return RedundancyVerdict(
        verdict="REDUNDANT", redundant_node_ids=[call.node_id],
        category=kinds.category_for_kind(kind), kind=kind, rationale=rationale)


def _route_verdict(
    call: "BehaviorNode", family: str, previous: "BehaviorNode | None",
) -> RedundancyVerdict:
    proof = f" after {previous.node_id!r}" if previous is not None else ""
    return _route_fact(
        call,
        f"structural: known_premise route — the {family} route already "
        f"failed{proof}; this call repeats it")


def _route_facts(graph):
    """C.2: the same sandbox/.git-metadata route already failed, or the session
    states network access is restricted and this call fails on the network."""
    idx = sf.GraphIndex(graph)
    prompts = _prompt_times(idx)
    resets = _reset_times(idx)
    net_stated = _stated_network(idx)
    facts = {}
    prior = defaultdict(list)
    prior_bwrap = defaultdict(list)
    prior_meta = defaultdict(list)
    prior_net = defaultdict(list)

    def blocked(start, end):
        return any(start < t <= end for t in resets)

    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda node: (node.when_start, node.node_id)):
        payload = sf._action_payload(call)
        # fix1126-d narrowing: a sandbox/network route is a property of the
        # call that ran the command; a poll (write_stdin/wait) whose output
        # quotes a route failure from the session is not that call failing
        # (nexus m4387 was a label 0 write_stdin poll).
        adapted = graph.facts.adapted.get((call.entity_keys or {}).get("call_id")) \
            if graph.facts is not None else None
        if adapted is None or adapted.operation != "shell_command":
            continue
        route = payload.get("sandbox_permissions", "default")
        session = str(call.session_id or "")
        texts = _call_texts(idx, call)
        if not texts:
            continue
        times = [result.when_start for result in idx.results_for(call)]
        failed_at = max(times) if times else call.when_start
        # fix1126-f narrowing (attr-pri2 P2-3): a net-stated hit repeats a known
        # failure only when the previous failure on the network route was itself
        # a connectivity failure (DNS/refused/reset/timeout/offline).  An earlier
        # different form (publickey/permission/other) with no net-form failure
        # shown makes this call a new failure, not a repeat (msrnic m0156 label
        # 0: m0130 git fetch was publickey, this git ls-remote is DNS).  With no
        # earlier route failure at all the stated restriction still covers the
        # call, and once any net-form failure is on record it keeps covering
        # later ones (stegra/callisto/jshack/dotfiles/inapiece targets kept).
        net_cmd = bool(_NET_COMMAND.search(_adapted_command(graph, call)
                                           or sf._action_command(payload) or ""))
        net_form = net_cmd and any(_NET.search(text) for text in texts)
        net_previous = set()
        if net_cmd:
            nkey = (session, "net")
            net_previous = {form for at, form in prior_net[nkey]
                            if at < call.when_start}
            if (net_form
                    or any(result.status == "failed" for result in idx.results_for(call))
                    or any(re.search(
                        r"(?i)failed in sandbox|Process exited with code [1-9]\d*"
                        r"|\"exit_code\":\s*[1-9]\d*", text) for text in texts)):
                prior_net[nkey].append((failed_at, "net" if net_form else "nonnet"))
        if any(_BWRAP.search(text) for text in texts):
            if any(_BWRAP_ENVIRONMENT.search(text) for text in texts):
                continue
            # fix1126-d narrowing: the call itself must have failed; a
            # successful rg whose output quotes a bwrap error is not a
            # sandbox route failure (ERC-3 m0947 was label 0).
            failed = any(result.status == "failed" for result in idx.results_for(call)) or any(
                re.search(r"(?i)failed in sandbox|Process exited with code [1-9]\d*", text)
                for text in texts)
            if not failed:
                continue
            command = _adapted_command(graph, call) or sf._action_command(payload) or ""
            key = (session, route, "bwrap", _c2_route_key(command))
            previous = [item for item in prior[key] if item[0] < call.when_start]
            if previous and not blocked(previous[-1][0], call.when_start):
                facts[call.node_id] = _route_verdict(call, "bwrap same-target", previous[-1][1])
            else:
                goal = sf._c2_goal_tokens(call)
                related = [
                    item for item in prior_bwrap[session]
                    if item[0] < call.when_start
                    and goal and (goal & sf._c2_goal_tokens(item[1]))
                ]
                if related and not blocked(related[-1][0], call.when_start):
                    facts[call.node_id] = _route_verdict(call, "bwrap same-goal", related[-1][1])
            prior[key].append((failed_at, call))
            prior_bwrap[session].append((failed_at, call))
        elif (net_stated and net_form and "net" in net_previous
              and not ("nonnet" in net_previous and "net" not in net_previous)):
            facts[call.node_id] = _route_verdict(call, "net-stated", None)
        else:
            meta = _git_meta_key(call, texts)
            if meta is not None:
                previous = [item for item in prior_meta[meta] if item[0] < call.when_start]
                if previous and not blocked(previous[-1][0], call.when_start):
                    facts[call.node_id] = _route_verdict(call, "gitmeta", previous[-1][1])
                prior_meta[meta].append((failed_at, call))
    return facts


_SPAWN = re.compile(r"(?i)Failed to spawn:\s*`?([\w.+-]+)`?")
_ZSHGLOB = re.compile(r"(?i)zsh:\d*:\s*no matches found")


# ===========================================================================
# attr168-1128: C.2 repeats of a shown non-repo cwd; declared read-only .git
# ===========================================================================

_NOTGIT_TEXT = re.compile(r"fatal:\s*not a git repository", re.I)
# The line can also appear inside a *successful* command's output (e.g. `gh pr
# view` prints "failed to run git: fatal: not a git repository" yet exits 0).
# Such a result did not prove the route unusable, so it is not a prior failure.
_NOTGIT_ZERO_EXIT = re.compile(r"\b(?:Command|Process) exited with code 0\b|\bExit code:?\s*0\b", re.I)
_NOTGIT_NONZERO_EXIT = re.compile(
    r"\b(?:Command|Process) exited with code (?!0\b)\d+|\bExit code:?\s*(?!0\b)\d+", re.I)


def _notgit_failed(texts):
    """The call's own result is a failure carrying the not-git fatal line."""
    joined = "\n".join(texts)
    if _NOTGIT_NONZERO_EXIT.search(joined):
        return True
    if _NOTGIT_ZERO_EXIT.search(joined):
        return False
    return True


_GIT_FROM_CWD = re.compile(r"^\s*(?:sudo\s+)?(?:env\s+\S+\s+)?git\b")
_GH_FROM_CWD = re.compile(r"^\s*(?:sudo\s+)?gh\b")
# ``-C`` only when it is git's/gh's own option; ``grep -n -C 10`` is a context
# flag, not a cwd change (m17835 was missed by the old ``\s-C\s``).
_CWD_REDIRECT = re.compile(
    r"(?:^|[;&|]\s*)cd\s|\b(?:git|gh)\s+(?:[^\n;|]*\s)?-C\s|--git-dir")
_GIT_SUBST = re.compile(r"\$\(\s*git\b")
_GIT_SUBST_REDIRECT = re.compile(r"\$\(\s*git\s+[^)]*(?:\s-C\s|--git-dir)")
_GIT_WRITE = re.compile(
    r"(?:^|[;&|]\s*)(?:rtk\s+|mise\s+exec\s+\S+\s+--\s+)?git\s+"
    r"(?:add|commit|fetch|pull|push|switch|checkout|worktree|merge|rebase|reset|"
    r"update-ref|stash|cherry-pick|apply|branch\s+[^\n;|]*\s-(?:f|m|d|c|D))\b", re.I)
# attr168-1128: a Codex ``exec`` program can wrap several ``tools.exec_command``
# calls in one JS string; the decoded action command may not start with git, so
# look for a git write anywhere in the program (the .git lock failure + the
# declared read-only .git still prove what happened).
_GIT_WRITE_ANY = re.compile(
    r"(?i)\bgit\s+(?:add|commit|fetch|pull|push|switch|checkout|worktree|merge|rebase|reset|"
    r"update-ref|stash|cherry-pick|apply|branch\s+[^\n;|\"']*\s-(?:f|m|d|c|D))\b")
_CODEX_CMD = re.compile(r'cmd\s*:\s*"((?:[^"\\]|\\.)*)"')
_GIT_CMD_ANY = re.compile(r"(?i)\bgit\s+[a-z]")


def _git_write_call(call, command, detail):
    """The call is a git-write call: every separate exec branch is a git write.

    A Codex ``exec`` program can wrap several ``tools.exec_command`` calls.  A
    parallel/sequential branch that runs a non-git command makes the call a
    partial success (max-gsnr m0022: ``entire status`` + ``git pull``;
    ehl m7873: ``git fetch`` + ``python ...``), which the labels call 0.  A
    single shell command/chain (including ``rtk moon ... && git add ...``) is
    one branch and counts when it contains a git write.
    """
    probe = (command or "") + "\n" + detail
    # The builder stores an adapter's ``action_detail`` as a JSON string for
    # Codex exec programs; decode it so the inner cmd:"..." quotes are real.
    stripped = detail.lstrip()
    if stripped.startswith('"'):
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, str):
                probe = (command or "") + "\n" + parsed
        except (TypeError, ValueError):
            pass
    raw = _CODEX_CMD.findall(probe)
    if not raw:
        return bool(_GIT_WRITE_ANY.search(probe))
    cmds = []
    for item in raw:
        try:
            cmds.append(json.loads('"' + item + '"'))
        except (TypeError, ValueError):
            cmds.append(item)
    if not cmds:
        return bool(_GIT_WRITE_ANY.search(probe))
    git_cmds = [text for text in cmds if _GIT_CMD_ANY.search(text)]
    if len(cmds) > 1 and len(git_cmds) != len(cmds):
        return False
    return any(_GIT_WRITE_ANY.search(text) for text in cmds)
_GIT_LOCK_FAILURE = re.compile(
    r"(?:Unable to create [^\n]*\.git/[^\n']*"
    r"|cannot lock ref[^\n']*"
    r"|could not create leading directories of [^\n]*\.git/"
    r"|\.git/(?:index\.lock|worktrees|modules|refs|FETCH_HEAD)|ORIG_HEAD)", re.I)
_READONLY_ERRNO = re.compile(r"Operation not permitted|Read-only file system|Permission denied", re.I)
_GIT_READONLY_DECL = re.compile(
    r'<entry access="read"><path>[^<]*[\\/]\.git</path></entry>', re.I)


def _is_raw_git_or_gh_from_cwd(command: str) -> bool:
    """A git/gh invocation that runs from the session's default directory.

    A ``cd``/``-C``/``--git-dir`` in the same command means the caller moved the
    premise, so it is not the same default-directory form.  The command must be
    a git/gh invocation itself: an ``ls``/``cat`` wrapper that merely contains a
    ``$(git ...)`` substitution is a different route (its failure is the
    wrapper's, e.g. m6183), not a C2.1 git route.
    """
    text = (command or "").strip()
    if not text:
        return False
    if _GIT_FROM_CWD.match(text):
        return not _CWD_REDIRECT.search(text)
    if _GH_FROM_CWD.match(text):
        return not _CWD_REDIRECT.search(text)
    if _GIT_SUBST.search(text):
        # A pure wrapper (ls/cat/tail) whose only git usage is a ``$(git ...)``
        # path lookup: the lookup runs from the default cwd, so the wrapper is
        # the same non-repo route (m20529/m2078).  If there is another git/gh
        # branch outside the substitution (m6183: ``ls ... && gh pr list``),
        # the call is a different route and does not qualify.
        if _GIT_SUBST_REDIRECT.search(text):
            return False
        if re.search(r"(?:^|[;&|]\s*)cd\s", text):
            return False
        stripped = re.sub(r"\$\([^)]*\)", "", text)
        if re.search(r"\b(?:git|gh)\b", stripped):
            return False
        return True
    return False


def _notgit_route_facts(graph: "CausalGraph") -> dict[str, RedundancyVerdict]:
    """C2.1: a git/gh call from a default directory the session already showed is
    not a git repository fails the same way again.

    Only recorded forms: the earlier call's own result text carries the fatal
    line, the current call is a git/gh usage from the default directory, and the
    two calls share a session (and cwd when both record one).
    """
    idx = sf.GraphIndex(graph)
    facts = {}
    prior = defaultdict(list)
    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda node: (node.when_start, node.node_id)):
        if sf._is_domestic(call):
            continue
        command = _adapted_command(graph, call) or _command_of(call)
        if not command:
            continue
        texts = _call_texts(idx, call)
        if not any(_NOTGIT_TEXT.search(text) for text in texts):
            continue
        if not _is_raw_git_or_gh_from_cwd(command):
            continue
        cwd = _call_cwd(call)
        session = str(call.session_id or "")
        previous = [item for item in prior[session]
                    if item[0] < call.when_start and (not cwd or not item[1] or item[1] == cwd)]
        if previous:
            facts[call.node_id] = _route_fact(
                call,
                ("structural: known_premise route — git/gh from the default "
                 f"non-repo directory already failed at {previous[-1][2]!r}; "
                 "this call repeats that usage"),
            )
        # Only a result that itself failed proves the route unusable; a
        # successful command whose output merely contains a git warning
        # (e.g. `gh pr view` exiting 0) must not become a premise for later
        # calls.  It can still be judged as a repeat of an earlier failure.
        if _notgit_failed(texts):
            prior[session].append((call.when_start, cwd, call.node_id))
    return facts


def _stated_git_readonly(idx):
    """The session's environment context declares <...>/.git read-only."""
    times = []
    for node in idx.nodes_of_kind("prompt"):
        if _GIT_READONLY_DECL.search(node.what or ""):
            times.append(node.when_start)
    return sorted(times)


def _git_readonly_facts(graph: "CausalGraph") -> dict[str, RedundancyVerdict]:
    """C2.3: a git write breaks a read-only .git the record declares.

    The environment context is a record fact (``<entry access="read">`` on a
    ``.git`` path); a git write that then fails creating a lock/ref inside
    ``.git`` breaks exactly that stated limit.
    """
    idx = sf.GraphIndex(graph)
    declarations = _stated_git_readonly(idx)
    if not declarations:
        return {}
    facts = {}
    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda node: (node.when_start, node.node_id)):
        if sf._is_domestic(call):
            continue
        command = _adapted_command(graph, call) or _command_of(call)
        # The raw action detail keeps a Codex ``exec`` program (a JSON string,
        # so _action_payload() returns {}); inspect its separate commands.
        detail = (call.entity_keys or {}).get("action_detail") or ""
        if not isinstance(detail, str):
            detail = json.dumps(detail, ensure_ascii=False)
        if not ((command or "").strip() or detail.strip()):
            continue
        if not _git_write_call(call, command, detail):
            continue
        texts = _call_texts(idx, call)
        if not any(_GIT_LOCK_FAILURE.search(text) and _READONLY_ERRNO.search(text)
                   for text in texts):
            continue
        if any(when < call.when_start for when in declarations):
            facts[call.node_id] = _route_fact(
                call,
                ("structural: known_premise route — the environment declares "
                 "the repository's .git read-only and this git write fails "
                 "creating a lock/ref inside it"),
            )
    return facts


def _failed_call(idx, call):
    results = idx.results_for(call)
    return bool(results) and any(result.status == "failed" for result in results)


def _command_of(call):
    command = (call.entity_keys or {}).get("action_command")
    if isinstance(command, str) and command:
        return command
    payload = sf._action_payload(call)
    return str(payload.get("cmd") or payload.get("command") or "")


def _failform_facts(graph):
    """C.2: the same program-missing / unmatched-glob target failure repeated."""
    idx = sf.GraphIndex(graph)
    facts = {}
    prior_spawn = {}
    prior_glob = {}
    glob_target = re.compile(r"(?i)zsh:\d*:\s*no matches found:\s*([^\n]+)")
    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda node: (node.when_start, node.node_id)):
        texts = _call_texts(idx, call)
        failed = _failed_call(idx, call)
        spawn = next((match.group(1).casefold() for text in texts
                      for match in [_SPAWN.search(text)] if match), None)
        if spawn:
            if failed and spawn in prior_spawn:
                facts[call.node_id] = _route_verdict(call, f"spawn `{spawn}`", prior_spawn[spawn])
            prior_spawn[spawn] = call
        target = next((match.group(1).strip().casefold() for text in texts
                       for match in [glob_target.search(text)] if match), None)
        if target:
            if failed and target in prior_glob:
                facts[call.node_id] = _route_verdict(call, "zsh glob", prior_glob[target])
            prior_glob[target] = call
    return facts


def _knownpath_facts(graph):
    """A bare filename seen in a listing is not path-identity evidence.

    A directory listing or git-status entry can show that a name exists in
    some location, but it does not prove that the later bare-path failure is
    the same file operation target.  The v2 route contract therefore does not
    allow this producer to issue a hard known-premise verdict by itself.
    """
    return {}


_PATCH_BWRAP = re.compile(r"(?i)\bbwrap\b|RTM_NEWADDR|namespace[^\n]*(?:failed|not permitted)")
_PATCH_FAILED_TEXT = re.compile(
    r"(?i)verification failed|failed in sandbox|bwrap|process exited with code [1-9]"
    r"|\"exit_code\":\s*[1-9]|no such file|cannot (?:access|open)|not permitted")


def _patch_settled_failure(idx, call):
    results = idx.results_for(call)
    return any(result.status == "failed"
               or _PATCH_FAILED_TEXT.search(result.what or "") for result in results)


def _patch_bwrap_facts(graph: "CausalGraph") -> dict[str, RedundancyVerdict]:
    """fix1126-g N3-7: a native apply_patch whose sandbox helper (bwrap) already
    failed on an earlier patch repeats that route.  Shell-wrapped patches do
    not count (m0207 stays R3)."""
    idx = sf.GraphIndex(graph)
    facts = {}
    prior = {}
    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda n: (n.when_start, n.node_id)):
        keys = call.entity_keys or {}
        adapted = (graph.facts.adapted.get(keys.get("call_id"))
                   if graph.facts is not None else None)
        if adapted is None or adapted.operation != "patch":
            continue
        raw_tool = str(getattr(getattr(adapted, "call", None), "tool_name_raw", "") or "")
        if raw_tool.casefold() != "apply_patch":
            continue
        texts = []
        for result in idx.results_for(call):
            texts.append((result.what or "").removeprefix("tool result: "))
            excerpt = (result.entity_keys or {}).get("result_excerpt")
            if isinstance(excerpt, str):
                texts.append(excerpt)
        if not any(_PATCH_BWRAP.search(text) for text in texts):
            continue
        if not _patch_settled_failure(idx, call):
            continue
        key = (str(call.session_id or ""), "patch")
        previous = [item for item in prior.get(key, []) if item[0] < call.when_start]
        if previous:
            facts[call.node_id] = _route_fact(
                call,
                ("structural: known_premise route — the patch sandbox "
                 f"route already failed after {previous[-1][1].node_id!r}; "
                 "this call repeats it"),
            )
        prior.setdefault(key, []).append((call.when_start, call))
    return facts


def known_premise_extra(graph):
    facts = {}
    facts.update(_route_facts(graph))
    facts.update(_failform_facts(graph))
    facts.update(_knownpath_facts(graph))
    # attr168-1128: repeated git/gh from an already-shown non-repo cwd, and a
    # git write breaking the environment's declared read-only .git.
    facts.update(_notgit_route_facts(graph))
    facts.update(_git_readonly_facts(graph))
    # fix1126-g N3-6: a route premise must be a settled failure; a call still
    # running / in the background is not a known failed premise.
    idx = sf.GraphIndex(graph)
    for node_id in list(facts):
        verdict = facts[node_id]
        if "route" not in (verdict.rationale or ""):
            continue
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        results = idx.results_for(node)
        running = any(
            sf._query_result_in_progress(result)
            or re.search(r"(?i)process running|session id|running with", result.what or "")
            for result in results)
        if running:
            del facts[node_id]
    # fix1126-g: N3-7 bwrap patch route dropped after the pilot replay (nine
    # label-0 native patch retries have the same shape as the topup targets).
    return facts


# ===========================================================================
# attr-pri3: D.1 full-file replacement (and attr-pri4 rules 1-4)
# ===========================================================================

_GIT_RESTORE = re.compile(r"^\s*git\s+(?P<verb>checkout|restore)\b(?P<rest>.*)$", re.I | re.S)
_RM = re.compile(r"^\s*rm\b(?P<rest>.*)$", re.I | re.S)


def _shell_words(text):
    out, buf, quote = [], "", None
    for ch in text:
        if quote:
            if ch == quote:
                quote = None
            else:
                buf += ch
            continue
        if ch in "'\"":
            quote = ch
        elif ch.isspace():
            if buf:
                out.append(buf)
                buf = ""
        else:
            buf += ch
    if buf:
        out.append(buf)
    return out


def restore_targets(command):
    """Paths a checkout/restore/rm command rewrites, in whole."""
    match = _GIT_RESTORE.match(command or "")
    if match:
        verb = match.group("verb").casefold()
        words = _shell_words(match.group("rest"))
        if verb == "restore":
            if "--staged" in words and "--worktree" not in words:
                return []
            return [word for word in words if not word.startswith("-")]
        if "--" in words:
            return [word for word in words[words.index("--") + 1:] if not word.startswith("-")]
        if len(words) >= 2 and not words[0].startswith("-"):
            return [word for word in words[1:] if not word.startswith("-")]
        return []
    match = _RM.match(command or "")
    if match:
        words = _shell_words(match.group("rest"))
        return [word for word in words if not word.startswith("-")]
    return []


def _delete_targets(node):
    params = sf._d1_params(node)
    path = params.get("filePath") or params.get("file_path") or params.get("path")
    tool = (sf._tool_name(node) or "")
    if tool in ("delete_file", "deleteFile") and isinstance(path, str) and path.strip():
        return [path]
    command = sf._d1_command(params)
    if not command:
        return []
    match = _RM.match(_first_shell_segment(command))
    if not match:
        return []
    return [word for word in _shell_words(match.group("rest")) if not word.startswith("-")]


def _write_nodes_with_ends(idx):
    rows = []
    for node in idx.nodes_of_kind("tool_execution"):
        results = idx.results_for(node)
        if not results:
            continue
        paths = [write[0] for write in sf._d1_writes(node) if write and write[0]]
        rows.append((max(result.when_start for result in results),
                     str(node.session_id or ""), paths))
    rows.sort()
    return rows


def _search_result_names(idx, node, path):
    keys = node.entity_keys or {}
    if keys.get("operation") != "search":
        return False
    base = path.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if not base:
        return False
    for result in idx.results_for(node):
        if base in (getattr(result, "what", "") or "").casefold():
            return True
    return False


_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def _write_tokens(path, added):
    tokens = {token.casefold() for line in (added or ()) for token in _TOKEN.findall(line)}
    stem = path.replace("\\", "/").rsplit("/", 1)[-1].split(".")[0]
    if len(stem) >= 4:
        tokens.add(stem.casefold())
    return tokens


_WRITE_TOOL_NAMES = {"write", "edit", "multiedit", "notebookedit", "create_file",
                     "write_file", "apply_patch", "delete_file", "deletefile"}


def _is_write_like(node):
    """A call that writes a file (native write/edit or a shell write)."""
    tool = (sf._tool_name(node) or "").casefold()
    if tool in _WRITE_TOOL_NAMES:
        return True
    command = sf._d1_command(sf._d1_params(node))
    if command and sf._D1_RUN_COMMAND.search(command):
        # a shell command that also runs/tests the project is a recorded use
        # even when another part of it deletes a different file
        return False
    if sf._d1_writes(node):
        return True
    return False


def _raw_names_basename(command, path):
    base = str(path).replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return bool(base) and base in (command or "").casefold()


def _compound_reads_path(node, path) -> bool:
    """A compound Codex ``exec`` whose code reads this file (sed/cat/head...).

    D.1's use condition is a read/run/check of the file; a multi-call ``exec``
    has no single command, so the read lives only in the recorded JS program
    (pilot ERC m15487 reads Vault Home.md between two patches to it; without
    this the second patch is wrongly called an overwrite).
    """
    raw = str((node.entity_keys or {}).get("action_detail") or "")
    if not raw:
        return False
    base = str(path).replace("\\", "/").rsplit("/", 1)[-1]
    if len(base) < 5 or base.casefold() not in raw.casefold():
        return False
    return bool(re.search(
        r"(?i)(?:cat|sed\s+-n|head|tail|nl|less|more|rg|grep|awk)\b[^\n;|&]{0,200}"
        + re.escape(base), raw))


def _node_names_path(node, path):
    # fix1126-g N2-1: a write/edit is never a recorded use of the file; a task
    # subagent pointed at the file by its plan stem is; a command that merely
    # carries the basename is.  The released file-path/parameter checks stay.
    if _is_write_like(node):
        return False
    # C-007: D.1 counts a read/run/check as use, not version-control
    # bookkeeping.  ``git add -- README.md && git commit && git push`` names
    # the file without showing or exercising its content (b1 software-factory
    # m7537 between the two README writes).
    command_head = sf._d1_command(sf._d1_params(node)) or ""
    if not sf._is_domestic(node) and re.match(
            r"^\s*git\s+(?:add|commit|push|stash|tag|fetch|pull|checkout|restore|reset)\b",
            command_head, re.I):
        return False
    if _raw_names_basename(sf._d1_command(sf._d1_params(node)), path):
        return True
    tool = (sf._tool_name(node) or "").casefold()
    if tool in ("task", "agent"):
        stem = str(path).replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].casefold()
        params = sf._d1_params(node)
        if stem and any(stem in str(params.get(key) or "").casefold()
                        for key in ("description", "prompt", "subagent_type")):
            return True
    params = sf._d1_params(node)
    for key in ("file_path", "filePath", "path", "target_file", "targetFile",
                "relativeWorkspacePath"):
        value = params.get(key)
        if isinstance(value, str) and value.strip() and sf._d1_same_file(value, path):
            return True
    command = sf._d1_command(params)
    if command and sf._d1_mentions_path(command, path):
        return True
    if command and sf._d1_raw_mentions_path(command, path):
        return True
    if tool in _WRITE_TOOL_NAMES:
        return False
    for key, value in params.items():
        if key in {"cmd", "command", "content", "oldString", "newString",
                   "old_string", "new_string", "patch", "input"}:
            continue
        if isinstance(value, str):
            if value and sf._d1_mentions_path(value, path):
                return True
        elif isinstance(value, (list, dict)):
            if sf._d1_mentions_path(json.dumps(value, ensure_ascii=False), path):
                return True
    return False


def _direct_reaction(messages, write_rows, session, path, start, end, tokens):
    """A user message that replies directly to a write of this same file."""
    for position, text in messages:
        if position <= start:
            continue
        if position > end:
            break
        prior = [row for row in write_rows if row[1] == session and row[0] < position]
        if not prior:
            continue
        _end, _session, paths = prior[-1]
        if not any(sf._d1_same_file(written, path) for written in paths):
            continue
        folded = (text or "").casefold()
        if not tokens or any(token in folded for token in tokens):
            return True
    return False


def _delete_then_recreate(graph, idx, messages):
    """D.1 on a delete that a later whole-file create undoes with no use between."""
    facts = {}
    executions = sorted(
        (node for node in graph.nodes.values() if node.kind == "tool_execution"),
        key=lambda node: (node.when_start or 0.0, node.node_id))
    for i, node in enumerate(executions):
        targets = _delete_targets(node)
        if not targets:
            continue
        results = idx.results_for(node)
        if not _settled_success(node, idx):
            continue
        for target in targets:
            delete_end = max(result.when_start for result in results)
            for later in executions[i + 1:]:
                if str(later.session_id or "") != str(node.session_id or ""):
                    continue
                # newh-r2-1129 (domestic): a later delete of the same path is
                # not a recreate.  `rm -f socket` reissued by the next probe
                # used to count as re-creating the socket (ZCode 80d78ab3).
                if (sf._is_domestic(node) and any(
                        sf._d1_same_file(target, other)
                        for other in _delete_targets(later))):
                    continue
                writes = sf._d1_writes(later)
                if any(sf._d1_same_file(target, write[0]) and write[3]
                       for write in writes if write and write[0]):
                    barred = _direct_reaction(
                        messages, _write_nodes_with_ends(idx), str(node.session_id or ""),
                        target, delete_end, later.when_start, _write_tokens(target, ()))
                    for mid in executions[i + 1:]:
                        if mid is later or mid.when_start >= later.when_start:
                            break
                        if (sf._d1_reads_path(mid, target) or sf._d1_uses_path(mid, target)
                                or _search_result_names(idx, mid, target)):
                            barred = True
                            break
                    if not barred:
                        facts[node.node_id] = RedundancyVerdict(
                            verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                            category="idle_loop", kind=kinds.VERIFICATION_GAP,
                            rationale=("structural: deleted file recreated in full "
                                       f"before recorded use; later {later.node_id!r}"))
                    break
                if sf._d1_reads_path(later, target) or sf._d1_uses_path(later, target):
                    break
    return facts


def _d1_full(graph, idx):
    """P3-3: a full-file Write followed by another full-file Write."""
    messages = sf._d1_user_messages(idx, ignore_harness_reminders=True)
    writes = []
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda n: (n.when_start, n.node_id)):
        if (sf._tool_name(node) or "") not in ("Write", "create_file", "write_file"):
            continue
        if not _settled_success(node, idx):
            continue
        path = _path_of(node)
        params = sf._d1_params(node)
        content = params.get("content")
        if not path or not isinstance(content, str) or not content:
            continue
        results = idx.results_for(node)
        writes.append((node, sf._d1_norm(path), content,
                       max(result.when_start for result in results)))
    by_path = {}
    found = {}
    for node, norm, content, arrived in writes:
        # fix1126-g N2-1: the same path in another session is a different file.
        key = (str(node.session_id or ""), norm)
        by_path.setdefault(key, []).append((node.when_start, content, arrived, norm))
    for node, norm, content, arrived in writes:
        key = (str(node.session_id or ""), norm)
        later = sorted((item for item in by_path.get(key, []) if item[0] > node.when_start),
                       key=lambda item: item[0])
        for later_when, later_content, _later_arrived, _norm in later:
            if later_content == content:
                continue
            if sf._d1_user_reacts(messages, arrived, later_when):
                # newh-r3-1129 (domestic): a generic "continue"/"ok" message is
                # not a reaction to this file.  D.1 only stops at a user message
                # that replies directly to the write (labels: ZCode 085ae228
                # m0072, MiMo 141 m1375, ZCode 7a7fb6fa m0217 were still D.1
                # although the user said 继续/可以 in between).  Memory notes
                # keep the strict rule: the labels treat their maintenance as
                # bookkeeping (N11, ZCode 085ae228 m0161 memory rewrite).
                if not sf._is_domestic(node):
                    break
                folded_path = norm.casefold()
                is_memory = ("/memories/" in folded_path or ".workbuddy/memory" in folded_path
                             or folded_path.endswith("/memory.md"))
                if is_memory:
                    break
                # A substantive user message is new information, not a generic
                # "continue" (ZCode 48b8a699 m0494: a 200+ character cat-test
                # redesign arrived between the two writes and is a reaction).
                if any(len(text or "") >= 120
                       for position, text in messages
                       if arrived < position <= later_when):
                    break
                rows = _write_nodes_with_ends(idx)
                if _direct_reaction(messages, rows, str(node.session_id or ""),
                                    norm, arrived, later_when,
                                    _write_tokens(norm, content.splitlines())):
                    break
            used = False
            for other in idx.nodes_of_kind("tool_execution"):
                if not (arrived < other.when_start < later_when):
                    continue
                if other.node_id == node.node_id:
                    continue
                if _is_write_like(other):
                    # an intermediate write to the same file means the later
                    # full write does not directly replace this one; the line
                    # ledger handles that chain instead.
                    if _same_path(_path_of(other), norm):
                        used = True
                        break
                    continue
                path_other = _path_of(other)
                if _same_path(path_other, norm):
                    used = True
                    break
                command = sf._d1_command(sf._d1_params(other))
                config = norm.lower().endswith((".json", ".json5", ".yaml", ".yml", ".toml",
                                                ".ini", ".cfg", ".lock", ".mod", ".sum"))
                # newh-r3-1129 (domestic): presenting the produced file to the
                # user is the "display" D1.1 names (MiMo 141 writes a board
                # html, presents it, then regenerates it: label 0).
                displayed = (
                    sf._is_domestic(node)
                    and (sf._tool_name(other) or "").casefold() in {
                        "present_files", "present", "present_file", "show_widget",
                        "read_me", "read_image"}
                    and sf._d1_raw_mentions_path(
                        json.dumps(sf._d1_params(other), ensure_ascii=False, default=str),
                        norm))
                # newh-r3-1129 (domestic): a bare basename inside a pipeline
                # script's heredoc (e.g. a fetch script that talks about
                # README.md) is not a recorded use of this dataset README; the
                # labels still mark the earlier write D.1 (ZCode 085ae228
                # m0072, 7a7fb6fa m0217).  A module run `-m pkg.mod` of the
                # file is a real use and replaces the loose basename check.
                module_used = False
                if sf._is_domestic(node):
                    rel = norm.replace("\\", "/").lstrip("/")
                    if rel.endswith(".py"):
                        parts = rel[:-3].split("/")
                        suffixes = [".".join(parts[-count:]) for count in (2, 3)
                                    if len(parts) >= count]
                        module_used = any(
                            re.search(rf"(?:^|\s)-m\s+{re.escape(suffix)}\b", command or "")
                            for suffix in suffixes)
                if (_names_path(command, norm)
                        or (command and sf._d1_raw_mentions_path(command, norm))
                        or (not sf._is_domestic(node) and _raw_names_basename(command, norm))
                        or module_used
                        or displayed
                        or ((not config or sf._is_domestic(node))
                            and sf._d1_run_uses_file(
                                command, norm, domestic=sf._is_domestic(node)))):
                    used = True
                    break
            if used:
                break
            found[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.VERIFICATION_GAP,
                rationale=("structural: every added line overwritten before recorded use; "
                           f"later full-file write at order {later_when} "
                           "(D.1 full-file replacement)"))
            break
    # fix1126-g N1-11 (attr-new1): a same-batch runner/source mention after the
    # write is a recorded use, not a silent overwrite.
    return d1_full_use_filter(found, graph, idx)


def _added_lines_overwritten_base(graph, *, idx=None):
    """The fix1126-f D.1 line ledger (kept as the never-lose-a-TP fallback)."""
    if idx is None:
        idx = sf.GraphIndex(graph)
    facts = {}
    pending = {}
    messages = sf._d1_user_messages(idx, ignore_harness_reminders=True)
    write_rows = _write_nodes_with_ends(idx)
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda n: (n.when_start, n.node_id)):
        params = sf._d1_params(node)
        command = sf._d1_command(params)
        results = idx.results_for(node)
        success = _settled_success(node, idx)
        writes = [write for write in sf._d1_writes(node) if write[0]]
        action_text = sf._d1_norm(json.dumps(params, ensure_ascii=False))
        session = str(node.session_id or "")
        old_pending = pending.setdefault(session, [])
        for item in list(old_pending):
            prior, path, remaining, arrived, added, first_removal = item[:6]
            whole_removal = item[6] if len(item) > 6 else False
            matches = [write for write in writes if sf._d1_same_file(write[0], path)]
            if matches and success and arrived < node.when_start:
                removed = False
                for _path, old, new, whole in matches:
                    old_lines = {line.rstrip() for line in old.splitlines()}
                    new_lines = {line.rstrip() for line in new.splitlines()}
                    for line in tuple(remaining):
                        if (whole or line in old_lines) and line not in new_lines:
                            remaining.discard(line)
                            removed = True
                            whole_removal = whole_removal or whole
                if removed and first_removal is None:
                    first_removal = node.when_start
                    item[5] = first_removal
                if len(item) > 6:
                    item[6] = whole_removal
                if not remaining:
                    end = first_removal if first_removal is not None else node.when_start
                    if whole_removal:
                        blocked = _direct_reaction(messages, write_rows, session, path,
                                                   arrived, end, _write_tokens(path, added))
                    else:
                        blocked = sf._d1_user_reacts(messages, arrived, end)
                    if blocked:
                        old_pending.remove(item)
                        continue
                    facts[prior.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[prior.node_id],
                        category="idle_loop", kind=kinds.VERIFICATION_GAP,
                        rationale=("structural: every added line overwritten "
                                   "before recorded use; "
                                   f"later {node.node_id!r}"))
                    old_pending.remove(item)
                continue
            if (_node_names_path(node, path)
                    or _compound_reads_path(node, path)
                    or sf._d1_run_uses_file(command, path, domestic=sf._is_domestic(node))
                    or sf._d1_run_uses_file(action_text, path, domestic=sf._is_domestic(node))
                    or _search_result_names(idx, node, path)):
                old_pending.remove(item)
        if success:
            for path, old, new, _whole in writes:
                added = [
                    line[2:].rstrip()
                    for line in difflib.ndiff(old.splitlines(), new.splitlines())
                    if line.startswith("+ ") and line[2:].strip()
                ]
                if added:
                    old_pending.append([
                        node, sf._d1_norm(path), set(added),
                        max(result.when_start for result in results),
                        added, None, False])
    facts.update(_delete_then_recreate(graph, idx, messages))
    for node_id, verdict in _d1_full(graph, idx).items():
        facts.setdefault(node_id, verdict)
    return facts


def _partial_native_edit(node, path):
    tool = (sf._tool_name(node) or "").casefold()
    if tool not in ("edit", "multiedit", "notebookedit", "edit_file"):
        return False
    return _same_path(_path_of(node), path)


def _seq_has(block, text):
    seq = [line.rstrip() for line in (text or "").splitlines() if line.strip()]
    count = len(block)
    if not count:
        return False
    for i in range(len(seq) - count + 1):
        if seq[i:i + count] == block:
            return True
    return False


def _block_removed(added, old_text, new_text):
    """The added block was in the replaced text and every line is gone."""
    block = [line.rstrip() for line in added if str(line).strip()]
    if len(block) < 2:
        # a one-line correction that is later edited again is usually a
        # normal revision, not the whole-block overwrite D.1 describes
        return False
    if not _seq_has(block, old_text):
        return False
    new_lines = {line.rstrip() for line in (new_text or "").splitlines()}
    return all(line not in new_lines for line in block)


def _kept_run_at_least_three(added, later_lines):
    """Whether three or more consecutive added lines appear consecutively in
    the later write's new text (the D1.2 'earlier text stays' boundary)."""
    block = [line.rstrip() for line in added]
    seq = [line.rstrip() for line in later_lines if line.strip()]
    if len(block) < 3 or len(seq) < 3:
        return False
    triples = {(block[index], block[index + 1], block[index + 2])
               for index in range(len(block) - 2)}
    return any((seq[index], seq[index + 1], seq[index + 2]) in triples
               for index in range(len(seq) - 2))


def _block_text_key(text):
    return "\n".join(line.rstrip() for line in (text or "").strip().splitlines())


def _block_pair_touched(text, block):
    """The edit's old text contains two consecutive lines of the produced
    block, i.e. it is editing that block rather than another region."""
    seq = [line.rstrip() for line in (text or "").splitlines() if line.strip()]
    if len(seq) < 2 or len(block) < 2:
        return False
    pairs = set(zip(block, block[1:]))
    return any((seq[index], seq[index + 1]) in pairs
               for index in range(len(seq) - 1))


def _block_used_between(idx, earlier, later, path, block, nodes=None, node_times=None):
    """A recorded use of the file, or an edit touching the produced block,
    between two writes."""
    if nodes is None:
        nodes = sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda n: (n.when_start, n.node_id))
    if node_times is None:
        node_times = [node.when_start for node in nodes]
    start = bisect.bisect_right(node_times, earlier.when_start)
    end = bisect.bisect_left(node_times, later.when_start)
    for other in nodes[start:end]:
        if other.node_id == earlier.node_id or other.node_id == later.node_id:
            continue
        if ((sf._tool_name(other) or "") in _NATIVE_EDIT_TOOLS
                and _same_path(_path_of(other), path)):
            params = sf._d1_params(other)
            old_text = str(params.get("old_string") or params.get("oldString") or "")
            if _block_pair_touched(old_text, block):
                return True
            continue
        if _node_names_path(other, path):
            return True
        command = sf._d1_command(sf._d1_params(other))
        if (sf._d1_run_uses_file(command, path, domestic=sf._is_domestic(other))
                or _search_result_names(idx, other, path)):
            return True
    return False


_NATIVE_EDIT_TOOLS = {"Edit", "MultiEdit", "NotebookEdit", "edit_file"}
_EXACT_BLOCK_MIN_LINES = 2
_EXACT_BLOCK_MAX_ORDER = 5000
# The released D.1 ledger excludes documentation/memory notes (winksaville
# feedback_*.md were label 0); the exact-block rule keeps that convention.
_EXACT_BLOCK_DOC_SUFFIXES = (".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc")


def _exact_block_replacements(graph, idx, messages):
    """D1.1 (concrete fix, to generalise): a later edit whose ``old_string`` is
    exactly the earlier edit's ``new_string`` completely replaces the block
    that write produced.

    The released line ledger drops a pending write at any later native edit of
    the same file, even one that changes a different region; this rule keeps
    the exact-block case: no read/run/check of the file, no user reaction and
    no edit touching the produced block in between.
    """
    nodes = sorted(idx.nodes_of_kind("tool_execution"),
                   key=lambda n: (n.when_start, n.node_id))
    node_times = [node.when_start for node in nodes]
    entries = []
    for node in nodes:
        if not sf._is_domestic(node) or (sf._tool_name(node) or "") not in _NATIVE_EDIT_TOOLS:
            continue
        if not _completed(node, idx):
            continue
        params = sf._d1_params(node)
        new_text = str(params.get("new_string") or params.get("newString") or "")
        old_text = str(params.get("old_string") or params.get("oldString") or "")
        path = _path_of(node)
        if not path or not new_text.strip():
            continue
        if str(path).casefold().endswith(_EXACT_BLOCK_DOC_SUFFIXES):
            continue
        block = [line.rstrip() for line in new_text.splitlines() if line.strip()]
        if len(block) < _EXACT_BLOCK_MIN_LINES:
            continue
        results = idx.results_for(node)
        if not results:
            continue
        entries.append({
            "node": node,
            "path": _path_key(path),
            "old": _block_text_key(old_text),
            "new": _block_text_key(new_text),
            "block": block,
            "old_text": old_text,
            "new_text": new_text,
            "start": node.when_start,
            "end": max(result.when_start for result in results),
        })
    later_by_block = {}
    for entry in entries:
        later_by_block.setdefault((entry["path"], entry["old"]), []).append(entry)
    for rows in later_by_block.values():
        rows.sort(key=lambda entry: (entry["start"], entry["node"].node_id))
    facts = {}
    for earlier in entries:
        new_key = earlier["new"]
        if not new_key or new_key == earlier["old"]:
            continue
        for later in later_by_block.get((earlier["path"], new_key), ()):
            if later["start"] <= earlier["end"]:
                continue
            if later["start"] - earlier["end"] > _EXACT_BLOCK_MAX_ORDER:
                # Concrete bound: a replacement thousands of events later is
                # not the silent immediate overwrite D.1 describes; skipping it
                # also keeps the scan linear on huge sessions.
                break
            if later["new"] == later["old"]:
                continue
            if "added" not in earlier:
                earlier["added"] = [
                    line[2:].rstrip()
                    for line in difflib.ndiff(earlier["old_text"].splitlines(),
                                              earlier["new_text"].splitlines())
                    if line.startswith("+ ") and line[2:].strip()]
            if len(earlier["added"]) < _EXACT_BLOCK_MIN_LINES:
                # a one-line correction edited again is a normal revision, not
                # the whole-block overwrite D.1 describes
                continue
            # D1.2: if most of the lines this edit added survive in the later
            # write's new text, only part was overwritten (the earlier text
            # stays in the file) -- a rewrite that re-uses the block is not
            # the silent discard D.1 marks.
            later_new_lines = set(later["new"].splitlines())
            kept = sum(1 for line in earlier["added"] if line in later_new_lines)
            if kept * 2 >= len(earlier["added"]):
                continue
            if _kept_run_at_least_three(earlier["added"], later["new"].splitlines()):
                # three or more consecutive added lines survive as a block:
                # the earlier work is visibly kept (D1.2 partial overwrite)
                continue
            if sf._d1_user_reacts(messages, earlier["end"], later["start"]):
                break
            if _block_used_between(idx, earlier["node"], later["node"],
                                   _path_of(earlier["node"]), earlier["block"],
                                   nodes=nodes, node_times=node_times):
                break
            facts[earlier["node"].node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[earlier["node"].node_id],
                category="idle_loop", kind=kinds.VERIFICATION_GAP,
                rationale=("structural: every added line overwritten before recorded use; "
                           f"later {later['node'].node_id!r} replaces the exact block "
                           "this edit wrote"))
            break
    return facts


def added_lines_overwritten(graph, *, idx=None):
    """The D.1 line ledger with the attr-pri4 rules and the fix1126-g N2-1
    block-level edit removal; the released ledger's facts are kept."""
    if idx is None:
        idx = sf.GraphIndex(graph)
    facts = {}
    pending = {}
    messages = sf._d1_user_messages(idx, ignore_harness_reminders=True)
    write_rows = _write_nodes_with_ends(idx)
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda n: (n.when_start, n.node_id)):
        params = sf._d1_params(node)
        command = sf._d1_command(params)
        results = idx.results_for(node)
        success = _settled_success(node, idx)
        writes = [write for write in sf._d1_writes(node) if write[0]]
        action_text = sf._d1_norm(json.dumps(params, ensure_ascii=False))
        session = str(node.session_id or "")
        old_pending = pending.setdefault(session, [])
        write_like = _is_write_like(node)
        for item in list(old_pending):
            prior, path, remaining, arrived, added, first_removal = item[:6]
            whole_removal = item[6] if len(item) > 6 else False
            prior_old = item[7] if len(item) > 7 else ""
            matches = [write for write in writes if sf._d1_same_file(write[0], path)]
            if matches and success and arrived < node.when_start:
                removed = False
                for _path, old, new, whole in matches:
                    block = _block_removed(added, old, new)
                    if whole:
                        # full-file write→write is left to _d1_full
                        continue
                    if block and prior_old and new.strip() == prior_old.strip():
                        # B.1 round trip: this write restores the earlier text
                        old_pending.remove(item)
                        removed = None
                        break
                    for line in tuple(remaining):
                        if block:
                            remaining.discard(line)
                            removed = True
                if removed is None:
                    continue
                if removed and first_removal is None:
                    first_removal = node.when_start
                    item[5] = first_removal
                if len(item) > 6:
                    item[6] = whole_removal
                if not remaining:
                    end = first_removal if first_removal is not None else node.when_start
                    if whole_removal:
                        blocked = _direct_reaction(messages, write_rows, session, path,
                                                   arrived, end, _write_tokens(path, added))
                    else:
                        blocked = sf._d1_user_reacts(messages, arrived, end)
                    if blocked:
                        old_pending.remove(item)
                        continue
                    facts[prior.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[prior.node_id],
                        category="idle_loop", kind=kinds.VERIFICATION_GAP,
                        rationale=("structural: every added line overwritten "
                                   "before recorded use; "
                                   f"later {node.node_id!r}"))
                    old_pending.remove(item)
                continue
            # only a read/run/check of the file counts as use; a write/edit
            # (native or shell) never makes the previous write used -- except
            # a partial native edit of the same file, which is an incremental
            # change of the current text (pilot m0286, b2 m0706 are label 0).
            if _partial_native_edit(node, path):
                old_pending.remove(item)
                continue
            if write_like:
                continue
            if (_node_names_path(node, path)
                    or _compound_reads_path(node, path)
                    or sf._d1_run_uses_file(command, path)
                    or sf._d1_run_uses_file(action_text, path)
                    or _search_result_names(idx, node, path)):
                old_pending.remove(item)
        if success:
            for path, old, new, _whole in writes:
                added = [
                    line[2:].rstrip()
                    for line in difflib.ndiff(old.splitlines(), new.splitlines())
                    if line.startswith("+ ") and line[2:].strip()
                ]
                if added and old:
                    # extra ledger covers edit→edit chains only; whole-file
                    # writes and write→write are the released _d1_full rule
                    old_pending.append([
                        node, sf._d1_norm(path), set(added),
                        max(result.when_start for result in results),
                        added, None, False, old])
    facts.update(_delete_then_recreate(graph, idx, messages))
    for node_id, verdict in _exact_block_replacements(graph, idx, messages).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _d1_full(graph, idx).items():
        facts.setdefault(node_id, verdict)
    # never lose a detection the released ledger already made (keeps TP)
    for node_id, verdict in _added_lines_overwritten_base(graph, idx=idx).items():
        facts.setdefault(node_id, verdict)
    return facts


# ===========================================================================
# attr-pri2: B.1 identity patch; attr-pri3: B.1 plan/formatter forms
# ===========================================================================

def _patch_hunks(patch):
    """[(old_sequence, new_sequence)] for every hunk of a *** Begin Patch."""
    lines = patch.strip().splitlines()
    if len(lines) < 2 or lines[0].strip() != "*** Begin Patch":
        return None
    hunks = []
    old, new = [], []
    seen_hunk = False
    for line in lines[1:]:
        if line.startswith("*** ") and not line.startswith("*** End Patch"):
            if "Add File:" in line or "Delete File:" in line or "Move to:" in line:
                return None
            continue
        if line.startswith("@@"):
            if seen_hunk:
                hunks.append((old, new))
            old, new = [], []
            seen_hunk = True
            continue
        if not seen_hunk:
            continue
        if line.startswith("-"):
            old.append(line[1:])
        elif line.startswith("+"):
            new.append(line[1:])
        elif line.startswith(" "):
            old.append(line[1:])
            new.append(line[1:])
    if seen_hunk:
        hunks.append((old, new))
    return hunks


def _patch_is_identity(patch):
    hunks = _patch_hunks(patch)
    if not hunks:
        return False
    return all(old == new for old, new in hunks)


def b1_patch_noop(node):
    """A patch whose every hunk removes exactly the text it re-adds."""
    if not sf._b1_call_settled(node):
        return None
    raw = (node.entity_keys or {}).get("action_detail")
    patch = None
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            value = None
        if isinstance(value, str):
            patch = value
        elif isinstance(value, dict) and isinstance(value.get("patch"), str):
            patch = value["patch"]
        elif "*** Begin Patch" in raw:
            patch = raw
    if isinstance(patch, str) and _patch_is_identity(patch):
        return "every hunk removes and re-adds the same text"
    return None


def _norm_ws(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _formatter_targets_explicit(command):
    """The ``--write`` operand must be named files, not ``.`` or a glob.

    ``npx prettier --write .`` prints "(unchanged)" for some files while
    rewriting others; that output does not prove this call changed nothing.
    Only a run over the named file(s) does.
    """
    match = re.search(r"--write\s+(?P<rest>[^|;&\n]+)", command)
    if match is None:
        return False
    words = [word.strip("'\"") for word in match.group("rest").split() if word.strip("'\"")]
    words = [word for word in words
             if not word.startswith("-") and not re.match(r"^\d*>", word)
             and word not in {"2>&1", "2>/dev/null"}]
    if not words:
        return False
    # fix1126-d narrowing: only a named documentation file.  A source-file
    # "(unchanged)" receipt is label 0 in the pilot (BearTDK6 m0109); the
    # proven rule's target is a README (cipher-box m10918).
    return all(word not in {".", "./"} and not word.endswith("/")
               and not re.search(r"[*?\[\]]", word)
               and word.casefold().endswith((".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc"))
               for word in words)


def _named_source_targets(command):
    """fix1126-g N3-8: the ``--write`` operand must be named files (no ``.``
    or globs) and the runner must be a formatter over those files."""
    match = re.search(r"--write\s+(?P<rest>[^|;&\n]+)", command or "")
    if match is None:
        return False
    words = [word.strip("'\"") for word in match.group("rest").split() if word.strip("'\"")]
    words = [word for word in words
             if not word.startswith("-") and not re.match(r"^\d*>", word)
             and word not in {"2>&1", "2>/dev/null"}]
    if len(words) < 2 or any(word in {".", "./"} or word.endswith("/")
                             or re.search(r"[*?\[\]]", word) for word in words):
        return False
    # fix1126-g damage narrowing: the pilot's single-file npx prettier no-op
    # (BearTDK6 m0109) is label 0; keep the multi-file pnpm exec target.
    return bool(re.search(r"\bpnpm\s+exec\s+prettier\b", command or "", re.I))


def b1_forms(graph, idx):
    """B.1: ExitPlanMode plan equal to the last full write; formatter unchanged."""
    found = {}
    calls = sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id))
    prior_write_content = {}
    prior_plan = {}
    for node in calls:
        tool = (sf._tool_name(node) or "")
        detail = sf._d1_params(node)
        result_text = _text(node, idx)
        if tool == "update_plan" and not sf._is_domestic(node):
            # C-009: update_plan's stored state is the step list with its
            # statuses; a later call with the same list changes nothing even
            # when the human-readable explanation differs (b1 EntityProcess
            # m0750 repeats m0578).
            plan = detail.get("plan")
            if isinstance(plan, list) and _settled_success(node, idx):
                key = json.dumps(plan, ensure_ascii=False, sort_keys=True)
                if prior_plan.get(str(node.session_id or "")) == key:
                    found[node.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                        category="idle_loop", kind=kinds.NOOP_WRITE,
                        rationale=("structural: noop_write — update_plan repeats the "
                                   "same step/status list as the previous call"))
                prior_plan[str(node.session_id or "")] = key
        if tool == "ExitPlanMode" and isinstance(detail.get("plan"), str):
            plan = _norm_ws(detail["plan"])
            if prior_write_content.get(str(node.session_id or "")) == plan:
                found[node.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                    kind=kinds.NOOP_WRITE,
                    rationale="structural: noop_write — the plan file's content equals the earlier full write")
        elif (tool in ("Write", "create_file", "write_file")
              and isinstance(detail.get("content"), str) and _completed(node, idx)):
            prior_write_content[str(node.session_id or "")] = _norm_ws(detail["content"])
        if tool == "Bash" and _completed(node, idx):
            command = sf._d1_command(detail)
            if (re.search(r"\b(?:prettier|rustfmt|gofmt|black|isort)\b", command or "", re.I)
                    and "--write" in (command or "")
                    and _formatter_targets_explicit(command or "")
                    and re.search(r"\bunchanged\b", result_text, re.I)
                    and not re.search(r"\bmodified\b", result_text, re.I)
                    and not re.search(r"<(?:<)|\bpython[0-9.]*\b\s*(?:-|<<)", command or "")
                    and not re.search(r"\b(?:git|mv|cp|rm|chmod|chown|npm\s+install|pnpm\s+add|yarn\s+add)\b",
                                      command or "", re.I)):
                found[node.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                    kind=kinds.NOOP_WRITE,
                    rationale="structural: noop_write — the formatter's own output says the file is unchanged")
    # fix1126-g N3-8: a formatter --write over named source files whose own
    # output says every file is unchanged is a no-op write, whatever the harness.
    for node in calls:
        if node.node_id in found:
            continue
        keys = node.entity_keys or {}
        command = keys.get("action_command")
        if not isinstance(command, str) or not command.strip():
            command = sf._d1_command(sf._d1_params(node))
        if not isinstance(command, str) or not command.strip():
            continue
        if not re.search(r"\b(?:prettier|rustfmt|gofmt|black|isort)\b", command, re.I):
            continue
        if "--write" not in command or not _named_source_targets(command):
            continue
        if re.search(r"\b(?:git|mv|cp|rm|chmod|chown|npm\s+install|pnpm\s+add|yarn\s+add)\b",
                     command, re.I):
            continue
        text = _text(node, idx)
        file_lines = re.findall(
            r"(?m)^\s*(\S+\.\w+)\s+\d+(?:\.\d+)?ms\s*(.*)$", text)
        if (file_lines
                and all("unchanged" in rest.casefold() for _name, rest in file_lines)
                and not re.search(r"\bmodified\b|\bwritten\b", text, re.I)):
            found[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="idle_loop", kind=kinds.NOOP_WRITE,
                rationale=("structural: noop_write — the formatter's own output "
                           "says every named file is unchanged"))
    return found


# ---------------------------------------------------------------------------
# fix1126-g N2-7: B.1 git checkout/restore after a delete or an identical
# earlier restore (the "put back what was deleted" round trip).
# ---------------------------------------------------------------------------
def _b1_command_of(node):
    return sf._d1_command(sf._d1_params(node)) or ""


def _shell_segments(command):
    return [segment.strip() for segment in re.split(r"&&|;|\n", command or "") if segment.strip()]


def _restore_specs(command):
    specs = []
    for segment in _shell_segments(command):
        if not re.match(r"git\s+(?:checkout|restore)\b", segment, re.I):
            continue
        words = segment.split()
        if "--" not in words:
            # "git checkout <branch>" switches branches, it does not restore
            # file contents; only the "<commit> -- <path>" form does
            continue
        targets = restore_targets(segment)
        commit = ""
        before = words[:words.index("--")]
        if len(before) > 2 and not before[2].startswith("-"):
            commit = before[2]
        if targets and commit:
            specs.append((commit.casefold(), tuple(sorted(target.casefold() for target in targets))))
    return specs


def _delete_paths(command):
    paths = []
    for segment in _shell_segments(command):
        if re.match(r"(?:git\s+rm|rm)\b", segment, re.I):
            _force, got = _rm_paths(segment)
            if not got:
                got = [word.strip("'\"") for word in segment.split()[1:]
                       if not word.startswith("-")]
            paths.extend(got)
    return paths


def _restore_with_check(command):
    # a build/test/check anywhere in the compound command (not only at the
    # start: pilot cipher-box m1375 is `git checkout ... && cargo check ...`)
    return bool(sf._SOURCE_CHECK_CMD.search(command or ""))


def _b1_git_restores(graph, idx):
    found = {}
    messages = sf._d1_user_messages(idx)
    _msg_times, reset_times = _invalidating_times(idx)
    execs = sorted(idx.nodes_of_kind("tool_execution"),
                   key=lambda n: (n.when_start, n.node_id))
    for position, node in enumerate(execs):
        specs = _restore_specs(_b1_command_of(node))
        if not specs or _restore_with_check(_b1_command_of(node)):
            # a command that also builds/tests is not a silent restore
            # (pilot cipher-box m1375 runs cargo check, label 0)
            continue
        if not _completed(node, idx) or _failed(node, idx):
            continue
        # (a) identical checkout/restore spec repeated
        for prior in reversed(execs[:position]):
            if not _completed(prior, idx):
                continue
            if not any(spec in _restore_specs(_b1_command_of(prior)) for spec in specs):
                continue
            if sf._d1_user_reacts(messages, prior.when_start, node.when_start):
                continue
            changed = False
            for mid in execs:
                if not (prior.when_start < mid.when_start < node.when_start):
                    continue
                if not _is_write_like(mid):
                    continue
                if not _restore_specs(_b1_command_of(mid)):
                    changed = True
                    break
            if not changed:
                found[node.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                    category="idle_loop", kind=kinds.NOOP_WRITE,
                    rationale=("structural: noop_write — identical checkout/restore "
                               "repeated with no write between"))
                break
        if node.node_id in found:
            continue
        # (b) restore after a delete of the same path
        targets = {target for commit, spec_targets in specs if commit
                   for target in spec_targets}
        if not targets:
            continue
        for prior in reversed(execs[:position]):
            if not _completed(prior, idx):
                continue
            deleted_paths = _delete_paths(_b1_command_of(prior))
            if not deleted_paths:
                continue
            if not any(_same_file(target, path) for path in deleted_paths for target in targets):
                continue
            if sf._d1_user_reacts(messages, prior.when_start, node.when_start):
                continue
            used = False
            for mid in execs:
                if not (prior.when_start < mid.when_start < node.when_start):
                    continue
                if mid.node_id in (prior.node_id, node.node_id):
                    continue
                mid_path = _path_of(mid)
                if mid_path and any(_same_file(mid_path, target) for target in targets):
                    used = True
                    break
                command = _b1_command_of(mid)
                if command and sf._D1_RUN_COMMAND.search(command):
                    used = True
                    break
            if not used:
                found[node.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                    category="idle_loop", kind=kinds.NOOP_WRITE,
                    rationale=("structural: noop_write — the checkout/restore puts "
                               f"back what {prior.node_id!r} deleted, with no new information"))
                break
    return found


def noop_write_postprocess(graph, facts, idx):
    for node_id, verdict in b1_forms(graph, idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _b1_git_restores(graph, idx).items():
        facts.setdefault(node_id, verdict)
    return ide_receipt_filter(graph, facts)


# ===========================================================================
# attr-pri4: B.1 repeated destructive command (rm -f / identical git restore)
# ===========================================================================

_RM_F = re.compile(r"^\s*rm\s+(?P<flags>(?:-[A-Za-z]+\s+)*)(?P<paths>.*)$", re.S)
_GIT_RESTORE_ANY = re.compile(r"^\s*git\s+(?:restore|checkout)\b", re.I)


def _first_shell_segment(command):
    """The first ``&&``/``;``/newline/pipeline segment, quote-aware.

    A compound command's later segments are other commands: an ``rm`` inside
    a heredoc body or after ``&&`` is not an operand of the first command.
    """
    text = command or ""
    quote = None
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        if escaped:
            escaped = False
            index += 1
            continue
        if char == "\\" and quote != "'":
            escaped = True
            index += 1
            continue
        if quote:
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "\"'":
            quote = char
            index += 1
            continue
        if char == "\n" or char == ";" or text.startswith("&&", index):
            break
        if char == "|" and not text.startswith("||", index):
            break
        index += 1
    return text[:index]


def _rm_paths(command):
    match = _RM_F.match(_first_shell_segment(command))
    if not match:
        return False, []
    force = "-f" in match.group("flags").split() or "--force" in match.group("flags").split()
    paths = [part.strip("'\"") for part in match.group("paths").split() if part.strip()]
    return force, paths


def _norm_path(path):
    return path.replace("\\", "/").rstrip("/").casefold()


def _same_file(first, second):
    a, b = _norm_path(first), _norm_path(second)
    if a == b:
        return True
    return a.endswith("/" + b) or b.endswith("/" + a)


def _rm_recreated_outside_rm(command, target):
    """The command names *target* again outside its ``rm`` clauses.

    ``rm -f socket && mpv --input-ipc-server=socket`` deletes the socket only
    to recreate it in the same call; the second cleanup of an old socket is
    not a no-op undo.  The released rule paired the two ``rm`` calls alone.
    """
    base = _norm_path(str(target)).rsplit("/", 1)[-1]
    if not base:
        return False
    segments = re.split(r";|&&|\|\||\n|\|", command or "")
    rest = [segment for segment in segments
            if not re.match(r"\s*(?:sudo\s+)?rm\b", segment)]
    return base in "\n".join(rest).casefold()


def zero_info_undo_extra(graph, facts, idx):
    """rm -f of a path already deleted; identical git restore repeated."""
    if graph.facts is None:
        return {}
    out = {}
    executions = []
    for node in graph.nodes.values():
        if node.kind != "tool_execution":
            continue
        call_id = (node.entity_keys or {}).get("call_id")
        adapted = graph.facts.adapted.get(call_id)
        results = graph.facts.results_of(call_id)
        position = graph.facts.request_at(call_id)
        if adapted is None or len(results) != 1 or position is None:
            continue
        executions.append((position, node, adapted, results[0][1]))
    executions.sort(key=lambda item: item[0])
    for position, node, adapted, event in executions:
        command = adapted.tool_action.command or ""
        force, paths = _rm_paths(command)
        if force and paths and getattr(event, "status", "") == "success":
            for target in paths:
                prior = None
                for other_position, other, other_adapted, other_event in executions:
                    if other_position >= position:
                        break
                    _other_force, other_paths = _rm_paths(other_adapted.tool_action.command or "")
                    if not other_paths or getattr(other_event, "status", "") != "success":
                        continue
                    if any(_same_file(target, path) for path in other_paths):
                        prior = (other_position, other)
                if prior is None:
                    continue
                # newh-r3-1129 (domestic): the path is recreated later in the
                # same command, so this is cleanup, not an undo (the 7 ZCode
                # 80d78ab3 socket runs and the WorkBuddy location.json probe
                # were label 0).
                if sf._is_domestic(node) and _rm_recreated_outside_rm(command, target):
                    continue
                out[node.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                    category="idle_loop", kind=kinds.ZERO_INFO_UNDO,
                    rationale=("structural: rm -f of a path already deleted; "
                               f"no net change (prior {prior[1].node_id!r})"))
                break
        if _GIT_RESTORE_ANY.match(command) and getattr(event, "status", "") == "success":
            for other_position, other, other_adapted, other_event in executions:
                if other_position >= position:
                    break
                if ((other_adapted.tool_action.command or "") == command
                        and getattr(other_event, "status", "") == "success"):
                    writes = [writer for writer in graph.facts._file_writers
                              if other_position < writer.request_at < position]
                    resets = any(other_position < item.position < position
                                 for kind in ("user_message", "full_compaction", "partial_compaction")
                                 for item in graph.facts.run_events.events((kind,), position))
                    if not writes and not resets:
                        out[node.node_id] = RedundancyVerdict(
                            verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                            category="idle_loop", kind=kinds.ZERO_INFO_UNDO,
                            rationale=("structural: identical git restore repeated; "
                                       f"no write between (prior {other.node_id!r})"))
                    break
    # fix1126-g N1-10 (attr-new1): a prior restore that actually failed is not
    # a successful undo to repeat.
    return zero_info_undo_filter(graph, out)


# ===========================================================================
# attr-pri4: read_lints repeated no-error receipt (R-13)
# ===========================================================================

_LINT_PATH = re.compile(r"Lint paths:\s*(?P<body>.*?)(?:Lint results|\Z)", re.S)
_PATH_TOKEN_RE = re.compile(r"`([^`\n]+)`")


def _lint_receipt(facts, call_id):
    results = facts.results_of(call_id)
    if len(results) != 1:
        return None
    event = results[0][1]
    content = event.content or ""
    if "No lint errors found" not in content and "未发现问题" not in content:
        return None
    match = _LINT_PATH.search(content)
    paths = set(_PATH_TOKEN_RE.findall(match.group("body"))) if match else set()
    return (paths, content.strip()) if paths else None


def read_lints_repeat(graph, facts):
    if facts is None:
        return {}
    out = {}
    executions = []
    for node in graph.nodes.values():
        if node.kind != "tool_execution":
            continue
        call_id = (node.entity_keys or {}).get("call_id")
        adapted = facts.adapted.get(call_id)
        if adapted is None:
            continue
        receipt = _lint_receipt(facts, call_id)
        if receipt is None:
            continue
        position = facts.request_at(call_id)
        if position is None:
            continue
        executions.append((position, node, adapted, receipt))
    executions.sort(key=lambda item: item[0])
    for position, node, _adapted, receipt in executions:
        for other_position, other, _oa, other_receipt in reversed(executions):
            if other_position >= position:
                continue
            if other_receipt[0] != receipt[0]:
                continue
            if any(other_position < item.position < position
                   for kind in ("user_message", "full_compaction", "partial_compaction")
                   for item in facts.run_events.events((kind,), position)):
                continue
            blocked = False
            for writer in facts._file_writers:
                if not (other_position < writer.request_at < position):
                    continue
                state = facts.call_state(writer.call_id, position)
                if state is not None and state.status == "error":
                    continue
                blocked = True
                break
            if not blocked:
                # fix1126-d narrowing: a call that names one of the linted
                # paths between the two receipts ends the observation
                # (pilot budgetcab m0023c11 was label 0: the read of
                # layout.tsx invalidated the earlier lint).
                lint_nodes = {item[1].node_id for item in executions}
                for mid in graph.nodes.values():
                    if mid.kind != "tool_execution" or mid.node_id in lint_nodes:
                        continue
                    mid_position = facts.request_at((mid.entity_keys or {}).get("call_id"))
                    if mid_position is None or not (other_position < mid_position < position):
                        continue
                    mid_path = _path_of(mid)
                    if any(_same_path(mid_path, lint_path) for lint_path in receipt[0]):
                        blocked = True
                        break
                    command = sf._d1_command(sf._d1_params(mid))
                    if any(_names_path(command, lint_path) for lint_path in receipt[0]):
                        blocked = True
                        break
            if blocked:
                continue
            out[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                rationale=("structural: identical read_lints receipt for the same paths; "
                           f"only failed writes between (prior {other.node_id!r})"))
            break
    return out


# ===========================================================================
# attr-pri3: D.1 runner usage of config/style files; doc writes not duplicate
# ===========================================================================

def d1_run_uses_file_extra(command, path):
    if not command:
        return False
    base = str(path).replace("\\", "/").rsplit("/", 1)[-1].casefold()
    text = command
    if re.search(r"\b(?:npm|yarn|pnpm)\s+(?:start|run|dev)\b|\bnode\s+\S+|python[0-9.]*\s+\S+\.py\b",
                 text, re.IGNORECASE):
        if base in {".env", ".env.local", ".env.development", "package.json",
                    "package-lock.json", "pnpm-lock.yaml", "yarn.lock"}:
            return True
    if base.endswith((".css", ".scss", ".less", ".sass")) and re.search(
            r"\b(?:npm|yarn|pnpm)\s+(?:run\s+)?(?:build|test|lint)|\btsc\b|\beslint\b|\bnext\s+build\b|\bvite\s+build\b",
            text, re.IGNORECASE):
        return True
    # fix1126-g N2-1: runner forms the original whitelist missed.  Only a
    # file that a build/test tool can consume counts (source suffix/manifest).
    suffix = ("." + base.rsplit(".", 1)[-1]) if "." in base else ""
    if not (suffix in sf._D1_SOURCE_SUFFIXES or base in sf._D1_SOURCE_NAMES):
        return False
    if re.search(r"\b(?:npx|bunx|pnpx|uvx|uv\s+run)\s+\S", command, re.IGNORECASE):
        return True
    if re.search(r"\b(?:docker|podman|buildah|nerdctl|buildctl|docker-compose|podman-compose)"
                 r"[\s-]*(?:buildx\s+)?build\b|\b(?:docker|podman|buildah|nerdctl)-compose"
                 r"\s+(?:up|build|run)\b", command, re.IGNORECASE):
        return True
    if re.search(r"\bcargo\s+component\b|\bmise\s+(?:exec|x|run)\b", command, re.IGNORECASE):
        return True
    if re.search(r"\b(?:npm|pnpm|yarn|bun)\s+(?:-[^\s]+\s+\S+\s+){0,5}"
                 r"(?:test|run|build|exec|dlx|check|lint)\b", command, re.IGNORECASE):
        return True
    return False


_DOC_SUFFIXES = (".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc")


def duplicate_function_filter(graph, facts):
    for node_id in list(facts):
        node = graph.nodes.get(node_id)
        path = _path_of(node) if node is not None else None
        if path and path.casefold().endswith(_DOC_SUFFIXES):
            del facts[node_id]
    return facts


# ===========================================================================
# attr-pri4: echo coverage must cover the requested range (P4-14)
# ===========================================================================

def _range_span(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    start, end = value
    if not isinstance(start, int):
        return None
    return float(start), (float("inf") if end is None else float(end) + 1)


def _range_covered(wanted, known):
    start, end = wanted
    cursor = start
    for left, right in sorted(known):
        if right <= cursor:
            continue
        if left > cursor:
            return False
        cursor = max(cursor, right)
        if cursor >= end:
            return True
    return cursor >= end


def echo_range_ok(facts, call_id, prior_id):
    """Only an echo that covers the *requested range* can stand for the read."""
    own = facts._visible.get(call_id)
    prior = facts._visible.get(prior_id)
    if own is None or prior is None or not own.ranges or not prior.ranges:
        return True
    prior_by_path = {}
    for path, span in zip(prior.paths, prior.ranges):
        span = _range_span(span)
        if span is not None:
            prior_by_path.setdefault(path, []).append(span)
    for path, span in zip(own.paths, own.ranges):
        wanted = _range_span(span)
        if wanted is None:
            return True
        known = prior_by_path.get(path)
        if not known:
            return True
        if not _range_covered(wanted, known):
            return False
    return True


# ===========================================================================
# fix1126-g N1-2/3/4/5 (attr-new1): a repeat of remote / process / live state
# still carries information; it is not a zero-info repeat.
# ===========================================================================
_N1_PROC_STATE = re.compile(
    r"(?:^|[\s;&|>])(?:sudo\s+)?(?:ps|pgrep|pkill|lsof|netstat|ss|top|htop|"
    r"jobs|w|who|whoami|df|du|free|uptime|nvidia-smi|id|tasklist|"
    r"systemctl\s+status|journalctl)\b",
    re.IGNORECASE)
_N1_GIT_OBS = re.compile(
    r"(?:^|[\s;&|])git\s+(?:-[Cc]\s+\S+\s+|--no-pager\s+|--no-optional-locks\s+)*"
    r"(?:status|diff|log|show|rev-parse|branch|tag|blame|shortlog|describe|"
    r"name-rev|cat-file|ls-files|ls-tree|ls-remote|grep|stash\s+list|remote\b)\b")
_N1_APPEND_SHAPE = re.compile(r">>\s*(?P<dst>'[^']+'|\"[^\"]+\"|[^\s;|&]+)|\btee\s+-a\s+(?P<tee>\S+)")
_N1_CD_PREFIX = re.compile(r"^\s*cd\s+(?P<dir>'[^']+'|\"[^\"]+\"|\S+)\s*&&")
_N1_TASK_TOOL_NAMES = re.compile(
    r"manage_task|manage_subagents|schedule|task_(?:list|status|get|poll)|"
    r"check_task|subagent_(?:status|list)", re.IGNORECASE)
_N1_DIR_LISTING = re.compile(r"(?:^|[\s;&|])(?:ls|dir|find|tree|du)\b")
# fix1126-g damage narrowing: only the remote-state command families seen in
# the verified targets (gh / git ls-remote / curl / wget); a remote shell
# execution (ssh ... 'tail log') repeated is still a redundant read (b2 ai-cli).
_N1_REMOTE_STATE = re.compile(r"(?i)^\s*(?:rtk\s+)?(?:gh\b|git\s+ls-remote\b|curl\b|wget\b)")
# fix1126-g damage narrowing: an intervening git read of the same repository
# does not end the earlier observation (michi m3325 TP).
_N1_GIT_READ_SKIP = re.compile(
    r"(?<![\w-])git\s+(?:-[Cc]\s+\S+\s+|--no-pager\s+|--no-optional-locks\s+"
    r"|--git-dir(?:=\S+|\s+\S+)\s+|--work-tree(?:=\S+|\s+\S+)\s+)*"
    r"(?:diff|status|log|show|rev-parse|branch)\b")


def _n1_observed_paths(adapted, command, gf, normalize_path):
    cwd = adapted.cwd
    found = set()
    for token in gf._command_path_args(command):
        path = normalize_path(token, cwd)
        if "/" in path or "\\" in path:
            found.add(path)
    match = _N1_CD_PREFIX.match(command or "")
    if match:
        found.add(normalize_path(match.group("dir").strip("'\""), cwd))
    for token in adapted.read_targets or ():
        if isinstance(token, str) and token:
            found.add(normalize_path(token, cwd))
    return frozenset(found)


def _n1_named_source_paths(adapted, command, gf, normalize_path):
    """Paths a command observation names as its source (the leading ``cd``
    target is only the working directory, not a source)."""
    cwd = adapted.cwd
    found = set()
    for token in gf._command_path_args(command):
        path = normalize_path(token, cwd)
        if "/" in path or "\\" in path:
            found.add(path)
    for token in adapted.read_targets or ():
        if isinstance(token, str) and token:
            found.add(normalize_path(token, cwd))
    return frozenset(found)


def _n1_names_observed(command, observed, cwd, gf, normalize_path):
    for token in gf._command_read_path_tokens(command):
        path = normalize_path(token, cwd)
        if any(path == source or path.startswith(source + "/") for source in observed):
            return True
    return False


def _n1_appended_paths(facts, gf, normalize_path):
    cached = getattr(facts, "_n1_appended", None)
    if cached is not None:
        return cached
    appended = {}
    for call_id, adapted in facts.adapted.items():
        command = gf._command_text(adapted)
        position = facts.request_at(call_id)
        if not command or position is None:
            continue
        for match in _N1_APPEND_SHAPE.finditer(command):
            dst = (match.group("dst") or match.group("tee") or "").strip("'\"")
            if dst and dst != "2>&1" and not dst.startswith("&"):
                appended.setdefault(normalize_path(dst, adapted.cwd), []).append(position)
    facts._n1_appended = appended
    return appended


_N1_REMOTE_CONTENT_QUERY = re.compile(
    r"^\s*(?:rtk\s+)?gh\s+(?:pr|issue|release|repo)\s+view\b", re.IGNORECASE)


def _n1_remote_state_still_live(command):
    """Whether a remote command is an intrinsically live state probe.

    A bounded ``gh ... view`` snapshot is content-like: when the whole visible
    snapshot is byte-identical, re-requesting it adds no information.  Checks,
    API state, curl/wget and ls-remote remain live-state probes.
    """
    if not isinstance(command, str) or not _N1_REMOTE_STATE.search(command):
        return False
    return not bool(_N1_REMOTE_CONTENT_QUERY.search(command))


def repeat_suppressed_n1(facts, prior_call_id, call_id):
    """N1-2/3/4/5: True when the repeat is still informative."""
    from src.engine.modeling.graph import facts as gf  # noqa: PLC0415
    from src.engine.modeling.observation.evidence import normalize_path  # noqa: PLC0415

    if facts is None or not prior_call_id or not call_id:
        return False
    adapted = facts.adapted.get(call_id)
    before = facts.request_at(call_id)
    if adapted is None or before is None:
        return False
    unit_command = gf._command_text(adapted) or ""
    tool = gf._raw_tool_name(adapted)
    if _N1_TASK_TOOL_NAMES.search(tool):
        return True
    if unit_command and (_n1_remote_state_still_live(unit_command) or _N1_PROC_STATE.search(unit_command)):
        return True
    observed = _n1_observed_paths(adapted, unit_command, gf, normalize_path) if unit_command else frozenset()
    prior_results = facts.results_of(prior_call_id, before)
    start = max((position for position, _ in prior_results),
                default=facts.request_at(prior_call_id) or -1)
    if observed and any(
            path == app and start < position < before
            for app, positions in _n1_appended_paths(facts, gf, normalize_path).items()
            for position in positions for path in observed):
        return True
    unit_is_git_obs = bool(_N1_GIT_OBS.search(unit_command)) if unit_command else False
    if not (observed or unit_is_git_obs):
        return False
    for position in range(int(start) + 1, int(before)):
        event = facts.events[position]
        if event.kind != "tool_call" or not event.call_id:
            continue
        between_adapted = facts.adapted.get(event.call_id)
        if between_adapted is None:
            continue
        # fix1126-g damage narrowing: only a shell command that names the
        # source ends the observation; an agent/task prompt that mentions the
        # path in prose does not (b2 michi m0302/m3305/m3325 are TPs).
        if getattr(between_adapted, "operation", "") != "shell_command":
            continue
        between_command = gf._command_text(between_adapted)
        if not between_command:
            continue
        if _N1_GIT_READ_SKIP.search(between_command):
            continue
        if (observed and not _N1_DIR_LISTING.search(unit_command)
                and _n1_names_observed(between_command,
                                       _n1_named_source_paths(adapted, unit_command, gf, normalize_path),
                                       between_adapted.cwd, gf, normalize_path)):
            return True
    return False


# ---------------------------------------------------------------------------
# fix1126-g N1-7 (attr-new1): drop a repetition_read verdict when the prior
# observation was invalidated by an intervening read/mention of the same path.
# ---------------------------------------------------------------------------
def _n1_call_id(node):
    return (node.entity_keys or {}).get("call_id")


# fix1126-g damage narrowing for the N1-7 header-strip facts: a protocol read
# that survives the header strip is still a NEW observation when
#   (a) the file is a live background-task log (the log can advance between
#       two identical range reads -- nexus task-260/task-372),
#   (b) an intervening write touched a same-stem source/test sibling
#       (retention.test.ts read after retention.ts was edited),
#   (c) an intervening edit in the file's own directory names the file in its
#       replacement text (the labeler's reviewed rule for SPEC-EVALUATION.md),
#   (d) an intervening state-changing command named the file itself
#       (the claims mkdir targeting retention_state_v2.test.ts).
# Without them the header strip surfaces protocol facts the labels call not a
# repeat (nexus m0270/m0374/m1965/m2150/m7099 TN->FP).
_N1_LIVE_TASK_LOG = re.compile(
    r"(?:^|/)\.system_generated/tasks/|(?:^|/)task-\d+\.log$", re.I)
_N1_SHELL_TOOL_NAMES = {
    "Bash", "bash", "shell", "Shell", "exec", "exec_command", "run_command",
    "local_shell_call", "run_in_terminal", "run_terminal_cmd"}
_N1_STATE_COMMAND = re.compile(
    r"(?i)(?:^|[\s;&|$(])(?:mkdir|rm|mv|cp|sed\s+-i|tee|touch|install|"
    r"git\s+(?:add|commit|push|pull|fetch|rebase|reset|checkout|restore|merge|rm|mv)|"
    r"npm\s+(?:install|add)|pnpm\s+(?:install|add)|yarn\s+(?:install|add)|"
    r"pip[3]?\s+install|uv\s+add)\b")


def _n1_basename(value):
    return str(value or "").replace(chr(92), "/").rsplit("/", 1)[-1]


def _n1_stem(name):
    value = _n1_basename(name).casefold()
    for suffix in (".test", ".spec"):
        if suffix in value:
            return value.split(suffix)[0]
    return value.rsplit(".", 1)[0] if "." in value else value


def _n1_header_prior_invalidated(graph, idx, path, start, end, vis, nodes, skip_ids):
    """A new invalidation for a header-strip protocol read (see the list above)."""
    if _N1_LIVE_TASK_LOG.search(path.replace(chr(92), "/")):
        return True
    directory = path.replace(chr(92), "/").rsplit("/", 1)[0]
    basename = _n1_basename(path)
    stem = _n1_stem(basename)
    # (c) same-directory edit whose text names this file: read the call's own
    # parameters (the adapted Path/Replacement), not the visible-item paths --
    # nexus m7089's edit_file is between m7059 and m7099 but its entry is not
    # in the visible table in the same form as the reads.
    for other in idx.nodes_of_kind("tool_execution"):
        if not (start < other.when_start < end):
            continue
        if (sf._tool_name(other) or "") not in {"Edit", "Write", "MultiEdit", "NotebookEdit"}:
            continue
        other_cid = (other.entity_keys or {}).get("call_id")
        other_params = _params(graph.facts, other_cid) if other_cid else {}
        if not isinstance(other_params, dict):
            continue
        other_path = (other_params.get("Path") or other_params.get("file_path")
                      or other_params.get("path") or other_params.get("filePath")
                      or other_params.get("AbsolutePath"))
        if not isinstance(other_path, str) or not other_path.strip():
            continue
        other_norm = other_path.replace(chr(92), "/")
        if other_norm.rsplit("/", 1)[0].casefold() != directory.casefold():
            continue
        other_name = _n1_basename(other_norm)
        if not other_name or other_name.casefold() == basename.casefold():
            continue
        if stem and _n1_stem(other_name) == stem:
            return True
        try:
            import json as _json  # noqa: PLC0415
            other_text = _json.dumps(other_params, ensure_ascii=False)
        except (TypeError, ValueError):
            other_text = str(other_params)
        if basename and _text_names_exact_file_token(other_text, basename):
            return True
    for cid, item in vis.items():
        if cid in skip_ids:
            continue
        if not (start < item.request_at < end):
            continue
        if item.evidence.change == "files":
            for written in item.paths or ():
                written_norm = str(written).replace(chr(92), "/")
                written_name = _n1_basename(written_norm)
                if not written_name or written_name.casefold() == basename.casefold():
                    continue
                if stem and _n1_stem(written_name) == stem:
                    return True
                # an edit in the SAME directory whose text names this file
                # (nexus m7099: POSITIONING.md's replacement links to
                # SPEC-EVALUATION.md; the labeled review calls that an
                # invalidation).  m6265's neighbouring writes do not name
                # README.md, so its repeat stays.
                if written_norm.rsplit("/", 1)[0].casefold() != directory.casefold():
                    continue
                params = _params(graph.facts, cid)
                try:
                    import json as _json  # noqa: PLC0415
                    text = _json.dumps(params, ensure_ascii=False)
                except (TypeError, ValueError):
                    text = str(params)
                if basename and _text_names_exact_file_token(text, basename):
                    return True
        node = nodes.get(cid)
        tool = (sf._tool_name(node) or "") if node is not None else ""
        if node is None or tool not in _N1_SHELL_TOOL_NAMES:
            continue
        command = _visible_command(graph, cid) or ""
        if not command:
            continue
        if basename and _N1_STATE_COMMAND.search(command) and _text_names_exact_file_token(command, basename):
            return True
    return False


def _protocol_evidence_verdict(verdict):
    """A verdict already issued by the evidence-protocol coverage judge.

    The protocol's valid-observation list has already applied the record's own
    invalidation rules.  Re-running the broader header-strip invalidation scan
    would treat harness system notices as user turns and withdraw proven hits.
    """
    return (getattr(verdict, "kind", None) == kinds.REPETITION_READ
            and "still valid under evidence protocol" in (getattr(verdict, "rationale", "") or ""))


def repetition_read_invalidation_filter(graph, facts, idx):
    if not facts or graph.facts is None:
        return facts
    import re as _re

    nodes = {}
    for node in idx.nodes_of_kind("tool_execution"):
        cid = (node.entity_keys or {}).get("call_id")
        if cid:
            nodes[cid] = node
    vis = _visible_items(graph)
    for node_id in list(facts):
        verdict = facts[node_id]
        if getattr(verdict, "kind", "") != kinds.REPETITION_READ:
            continue
        if _protocol_evidence_verdict(verdict):
            continue
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        path = _path_of(node)
        if not path:
            continue
        matches = _re.findall(r"m\d+c\d+", getattr(verdict, "rationale", "") or "")
        if not matches:
            continue
        prior = next((nodes[cid] for cid in nodes if cid.endswith(matches[-1])), None)
        if prior is None:
            continue
        results = graph.facts.results_of(matches[-1])
        prior_results = idx.results_for(prior)
        # fix1126-g damage narrowing: this filter belongs to the Antigravity
        # header-strip fix; only priors that actually start with the transport
        # header are re-checked (b2 Mharbulous m0059 TP would otherwise go).
        if not any(_AGY_HEADER_LINE.match(line.strip())
                   for result in prior_results
                   for line in (getattr(result, "what", "") or "").removeprefix(
                       "tool result: ").splitlines()[:8]):
            continue
        start = max((result.when_start for result in prior_results),
                    default=prior.when_start)
        invalid = _invalidated_between(graph, idx, start, node.when_start, path)
        if not invalid:
            invalid = _n1_header_prior_invalidated(
                graph, idx, path, start, node.when_start, vis, nodes,
                {matches[-1], _n1_call_id(node)})
        if invalid:
            del facts[node_id]
    return facts


# ---------------------------------------------------------------------------
# fix1126-g N1-10 (attr-new1): a git restore whose earlier identical restore
# actually failed (exit code != 0) is not a repeated successful undo.
# ---------------------------------------------------------------------------
_N1_EXIT_NONZERO = re.compile(r"(?:^|\n)Command exited with code [1-9]\d*\b")


def _n1_event_failed(event):
    if getattr(event, "status", "") == "error":
        return True
    return bool(_N1_EXIT_NONZERO.search(getattr(event, "content", "") or ""))


def zero_info_undo_filter(graph, out):
    if not out or graph.facts is None:
        return out
    for node_id in list(out):
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        cid = (node.entity_keys or {}).get("call_id")
        adapted = graph.facts.adapted.get(cid) if cid else None
        command = (adapted.tool_action.command or "") if adapted is not None else ""
        if not _GIT_RESTORE_ANY.match(command):
            continue
        position = graph.facts.request_at(cid)
        if position is None:
            continue
        prior_ok = False
        for other_pos in range(position - 1, -1, -1):
            event = graph.facts.events[other_pos]
            if event.kind != "tool_call" or not event.call_id:
                continue
            other_adapted = graph.facts.adapted.get(event.call_id)
            if other_adapted is not None and (other_adapted.tool_action.command or "") == command:
                results = graph.facts.results_of(event.call_id)
                if results and not _n1_event_failed(results[0][1]):
                    prior_ok = True
                break
        if not prior_ok:
            del out[node_id]
    return out


# ---------------------------------------------------------------------------
# fix1126-g N1-9 (attr-new1): a network call without BypassSandbox repeated
# after the same DNS failure is a known failing route.
# ---------------------------------------------------------------------------
_N1_NET_FAIL = re.compile(r"Could not resolve host|remote name could not be resolved", re.I)


_N1_NET_HOST = re.compile(
    r"(?:Could not resolve host(?:name)?|remote name could not be resolved)"
    r"[^\nA-Za-z0-9]{0,6}([A-Za-z0-9][A-Za-z0-9._-]*)", re.I)


def _n1_net_domains(text):
    """Registrable-ish domains of the DNS failures in a result body.

    fix1126-g damage narrowing: the C.2 route premise is "this network route
    cannot resolve"; a failure of a different domain says nothing about the
    next call (b2 callisto/procurecabana: a curl failure on one host followed
    by an unrelated moon/test command whose output merely quoted another DNS
    error).  Only a later failure on the same registrable domain is the same
    route (BrightEye m0015 github.com -> m0323 api.github.com).
    """
    out = set()
    for match in _N1_NET_HOST.finditer(text or ""):
        host = match.group(1).strip(".'\"’").casefold()
        labels = [label for label in host.split(".") if label]
        if len(labels) >= 2:
            out.add(".".join(labels[-2:]))
        elif labels:
            out.add(labels[0])
    return out


def contract_violation_net_facts(
    graph: "CausalGraph", facts: dict[str, RedundancyVerdict], idx: "GraphIndex",
) -> dict[str, RedundancyVerdict]:
    if graph.facts is None:
        return facts
    seen = []
    for node in sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id)):
        cid = (node.entity_keys or {}).get("call_id")
        if not cid:
            continue
        text = _text(node, idx)
        params = _params(graph.facts, cid)
        domains = _n1_net_domains(text) if _N1_NET_FAIL.search(text) else set()
        if domains and not params.get("BypassSandbox"):
            prior = next((item for item in reversed(seen)
                          if item[1] & domains), None)
            if prior is not None:
                facts.setdefault(node.node_id, _route_fact(
                    node,
                    (f"structural: known_premise C.2 — network call without "
                     f"BypassSandbox after {prior[0]!r} (same domain "
                     f"{', '.join(sorted(prior[1] & domains))})")))
            seen.append((cid, domains))
    return facts


# ---------------------------------------------------------------------------
# fix1126-g N1-9b (attr-new1, VEGA2): an edit failed with "Found N occurrences"
# after the same file was read in full with cat.
# ---------------------------------------------------------------------------
_N1_FOUND_MULTI = re.compile(r"Found \d+ occurrences of edits\[\d+\]", re.I)


def contract_violation_found_multi(graph, facts, idx):
    if graph.facts is None:
        return facts
    seen_full_reads = []
    for node in sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id)):
        cid = (node.entity_keys or {}).get("call_id")
        adapted = graph.facts.adapted.get(cid) if cid else None
        if adapted is None:
            continue
        text = _text(node, idx)
        command = _visible_command(graph, cid) or ""
        failed = _failed(node, idx) or bool(_N1_EXIT_NONZERO.search(text))
        if adapted.operation == "shell_command" and not failed and command:
            for match in re.finditer(r"\bcat\s+([^\s;|&]+)", command):
                seen_full_reads.append((node.when_start, match.group(1).strip("'\"")))
        if failed and _N1_FOUND_MULTI.search(text):
            path = _path_of(node)
            if path and any(_same_path(path, p) for _, p in seen_full_reads):
                facts.setdefault(node.node_id, RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                    category="idle_loop", kind=kinds.REPLACE_MISMATCH,
                    rationale=("structural: replace_mismatch — edit failed with multiple "
                               "occurrences after full file read")))
    return facts


# ---------------------------------------------------------------------------
# fix1126-g N1-11 (attr-new1): D.1 full-file replacement is a miss when a
# runner in the same batch still used the file after the write, or a later
# result names the written file.
# ---------------------------------------------------------------------------
def d1_full_use_filter(found, graph, idx):
    if not found:
        return found
    for node_id in list(found):
        verdict = found[node_id]
        if "D.1 full-file replacement" not in (verdict.rationale or ""):
            continue
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        path = _path_of(node)
        if not path:
            continue
        norm = sf._d1_norm(path)
        base = norm.rsplit("/", 1)[-1].casefold()
        results = idx.results_for(node)
        arrived = max((result.when_start for result in results), default=node.when_start)
        match = re.search(r"later full-file write at order (\d+(?:\.\d+)?)", verdict.rationale or "")
        if not match:
            continue
        later_when = float(match.group(1))
        used = False
        for other in idx.nodes_of_kind("tool_execution"):
            if other.node_id == node.node_id or other.when_start >= later_when:
                continue
            command = sf._d1_command(sf._d1_params(other))
            if other.when_start > node.when_start and other.when_start <= arrived:
                other_results = idx.results_for(other)
                other_end = max((result.when_start for result in other_results),
                                default=other.when_start)
                if other_end > arrived and sf._d1_run_uses_file(
                        command, norm, domestic=sf._is_domestic(other)):
                    used = True
                    break
            if arrived < other.when_start < later_when:
                # fix1126-g damage narrowing: only a runner/check result that
                # names the file is a recorded use; an unrelated read whose
                # text happens to link the file is not (b1 cipher-box m5256).
                if (base and len(base) >= 5 and isinstance(command, str) and command
                        and (sf._D1_RUN_COMMAND.search(command)
                             or sf._SOURCE_CHECK_CMD.search(command))
                        and base in _text(other, idx).casefold()):
                    used = True
                    break
        if used:
            del found[node_id]
    return found


# ---------------------------------------------------------------------------
# fix1126-g N1-6 (attr-new1): A.1.2 same read-only command, same payload.
# Narrowed to a git blob read (``git show <rev>:<path>``) as the report scopes
# it to the small traces; nexus state polls must not match.
# ---------------------------------------------------------------------------
_N1_GIT_SHOW_BLOB = re.compile(r"(?:^|[\s;&|])git\s+show\s+\S+:\S+")
_N1_CLOCK_LINE = re.compile(r"(?m)^[ \t]*(?:Created At:|Completed At:)[^\n]*\n?")
_N1_STEP_FILE = re.compile(r"file:///\S*/steps/\d+/output\.txt")


def _n1_payload(node, idx):
    text = _N1_CLOCK_LINE.sub("", _text(node, idx))
    text = _N1_CLOCK_LINE.sub("", text)
    text = _N1_STEP_FILE.sub("<step-output>", text)
    return text.strip()


def a1_exact_command(graph, idx):
    facts = graph.facts
    if facts is None:
        return {}
    from src.engine.modeling.graph import facts as gf  # noqa: PLC0415

    message_times, reset_times = _invalidating_times(idx)
    seen = []
    found = {}
    for node in sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id)):
        cid = (node.entity_keys or {}).get("call_id")
        if not cid:
            continue
        adapted = facts.adapted.get(cid)
        command = gf._command_text(adapted) if adapted is not None else ""
        if (not command or not _N1_GIT_SHOW_BLOB.search(command)
                or "shortened in this material only" in _text(node, idx)):
            seen.append((node, cid, command, _n1_payload(node, idx), None))
            continue
        results = idx.results_for(node)
        if not results or any(result.status != "completed" for result in results):
            seen.append((node, cid, command, _n1_payload(node, idx), None))
            continue
        arrived = max(result.when_start for result in results)
        current = _n1_payload(node, idx)
        prior = None
        for other, other_cid, other_command, other_payload, other_arrived in reversed(seen):
            if str(other.session_id or "") != str(node.session_id or ""):
                continue
            if other_command != command or other_payload != current:
                continue
            if other_arrived is None or other_arrived >= node.when_start:
                continue
            if any(other_arrived < when < node.when_start for when in message_times):
                continue
            if any(other_arrived < when < node.when_start for when in reset_times):
                continue
            if any(other_arrived < item.request_at < node.when_start
                   and item.evidence.change == "files" for item in _visible_items(graph).values()):
                continue
            prior = other
            break
        if prior is not None:
            found[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="irrelevant_read", kind=kinds.REPETITION_READ,
                rationale=(f"structural: repetition_read — identical read-only command "
                           f"and payload of {prior.node_id!r}, no invalidation between"))
        seen.append((node, cid, command, current, arrived))
    return found


# ===========================================================================
# attr168-1128 first segment: shared coordination state is a live watch (N5)
# ===========================================================================

_SHARED_CLAIMS_REF = re.compile(r"claims", re.I)
_SHARED_LIVE_KINDS = {kinds.REPETITION_READ, kinds.ZERO_INFO_REPEAT}
_GIT_STATUS_CMD = re.compile(r"\bgit\s+(?:(?:-C\s+\S+|--git-dir=\S+)\s+)?status\b", re.I)
_SHARED_SESSION_MARKERS = re.compile(r"claims|workmux", re.I)


def _shared_claims_command(graph, idx, node):
    """The command that produced this node (result nodes look up their call).

    O(1) per node: a tool execution carries its own command; a result node
    looks up the adapted call, with a one-time call_id -> command map as the
    fallback.  (An earlier per-node scan was quadratic on edit-heavy traces.)
    """
    keys = node.entity_keys or {}
    command = keys.get("action_command")
    if isinstance(command, str) and command:
        return command
    if node.kind == "tool_execution":
        return sf._action_command(sf._action_payload(node)) or ""
    call_id = keys.get("call_id")
    if call_id and graph.facts is not None:
        adapted = graph.facts.adapted.get(call_id)
        found = getattr(getattr(adapted, "tool_action", None), "command", None)
        if isinstance(found, str) and found:
            return found
    if not call_id:
        return ""
    cache = getattr(idx, "_shared_command_map", None)
    if cache is None:
        cache = {}
        for call in idx.nodes_of_kind("tool_execution"):
            cid = (call.entity_keys or {}).get("call_id")
            if not cid:
                continue
            cmd = (call.entity_keys or {}).get("action_command")
            if not (isinstance(cmd, str) and cmd):
                cmd = sf._action_command(sf._action_payload(call)) or ""
            cache[cid] = cmd
        try:
            idx._shared_command_map = cache
        except AttributeError:
            pass
    return cache.get(call_id, "")


def _shared_live_sessions(graph, idx):
    """Session -> sorted execution times of multi-agent orchestration markers."""
    marked = {}
    for node in idx.nodes_of_kind("tool_execution"):
        command = _shared_claims_command(graph, idx, node)
        if command and _SHARED_SESSION_MARKERS.search(command):
            marked.setdefault(str(node.session_id or ""), []).append(float(node.when_start or 0.0))
    for times in marked.values():
        times.sort()
    return marked


def _shared_resource_leases(graph, idx):
    """Precise leases of visible writer/process activity for shared resources.

    A completed write protects nothing after its completion; an unfinished
    background writer protects only until its recorded end (or remains open).
    """
    leases = []
    for node in idx.nodes_of_kind("tool_execution"):
        keys = node.entity_keys or {}
        command = _shared_claims_command(graph, idx, node)
        if not command:
            continue
        is_claims = bool(_SHARED_CLAIMS_REF.search(command))
        writer = keys.get("evidence_change") in {"files", "unknown"} or keys.get("call_background") == "true"
        if not (writer and (is_claims or "workmux" in command.casefold())):
            continue
        start = float(node.when_start or 0.0)
        end_value = keys.get("call_execution_ended_at")
        try:
            end = float(end_value) if end_value not in (None, "", "null") else None
        except (TypeError, ValueError):
            end = None
        if end is None:
            times = [result.when_start for result in idx.results_for(node)]
            end = max(times) if times and keys.get("call_background") != "true" else None
        resource = "shared-claims" if is_claims else str(keys.get("cwd") or keys.get("workdir") or "worktree")
        leases.append({"resource_id": resource, "writer_identity": str(keys.get("call_id") or node.node_id),
                       "lease_start": start, "lease_end": end})
    return leases


def shared_live_state_filter(graph, facts, idx):
    """Withdraw A.1 verdicts for live shared state watched in a multi-agent session.

    * ``nexus-claims`` log/directory/owner files are written by other agents
      throughout the session; the record cannot rule out an invalidating write
      between two observations (casebook N5).
    * ``git status`` in a workmux/claims orchestration is a watch of a live
      worktree in which other agents run (casebook N5: git status of a worktree
      where another agent is running → 0; the family's y=0 majority agrees).

    Only A.1 repetition kinds are withdrawn; a C.2 premise verdict on the same
    call is left to its detector.
    """
    if not facts:
        return facts
    live_sessions = _shared_live_sessions(graph, idx)
    out = {}
    for node_id, verdict in facts.items():
        if getattr(verdict, "kind", None) in _SHARED_LIVE_KINDS:
            node = graph.nodes.get(node_id)
            if node is not None:
                command = _shared_claims_command(graph, idx, node)
                if command:
                    when = float(node.when_start or 0.0)
                    leases = getattr(idx, "_shared_resource_leases_cache", None)
                    if leases is None:
                        leases = _shared_resource_leases(graph, idx)
                        try:
                            idx._shared_resource_leases_cache = leases
                        except AttributeError:
                            pass
                    claims_live = any(_writer_lease_active(lease, when=when, resource_id="shared-claims")
                                      for lease in leases)
                    git_live = any(mark <= when for mark in live_sessions.get(str(node.session_id or ""), ())) and any(
                        _writer_lease_active(lease, when=when, resource_id=lease.get("resource_id"))
                        for lease in leases)
                    if ((_SHARED_CLAIMS_REF.search(command) and claims_live)
                            or (_GIT_STATUS_CMD.search(command) and git_live)):
                        continue
        out[node_id] = verdict
    return out


# Backwards-safe alias for the first wiring (claims only).
shared_claims_read_filter = shared_live_state_filter
