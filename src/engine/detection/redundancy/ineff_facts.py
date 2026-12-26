"""Graph facts for the low-efficiency small types A.2 and F.1-F.6.

This module is the fact-extraction half of the 11-27 graph criteria: for one
graph node it returns the plain facts each rule in ``ineff_rules.py`` reads.
It decides nothing and calls no model.  The shared graph view and the shell
helpers live in ``ineff_candidates.py``; nothing here adds a node or an edge.

The rules and their thresholds are the ones written into
``ppt1/materials/分类2.1-冗余类型扩充.md`` section 3 F ("11-27 用户同意") and
``bench1123/ineff/definition.v2.md``.
"""
from __future__ import annotations

import bisect
import json
import posixpath
import re
from collections import defaultdict
from html import unescape as html_unescape

from src.engine.detection.redundancy import ineff_candidates as ic
from src.engine.semantics.shell_words import command_effect


# ---------------------------------------------------------------------------
# Raw call facts
# ---------------------------------------------------------------------------


def _raw_command_of(row, full=True):
    """The shell command the raw record carried, before graph normalisation.

    ``full=False`` keeps the base (11-28) extraction; the extended
    ``exec_command`` form is only used by the F.4 fact layer so the other
    types keep their baseline commands.
    """
    arguments = row.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, TypeError):
            arguments = None
    if isinstance(arguments, dict):
        for key in ("command", "cmd", "input", "patch"):
            value = arguments.get(key)
            if isinstance(value, list) and value:
                words = [str(item) for item in value]
                if len(words) > 2 and basename(words[0]).casefold() in {"bash", "sh", "zsh", "dash"} \
                        and words[1] in {"-lc", "-c"}:
                    return " ".join(words[2:])
                return " ".join(words)
            if isinstance(value, str) and value.strip():
                return value
    raw = row.get("arguments_raw")
    if isinstance(raw, str) and raw.strip():
        if full:
            # Codex's exec wrapper around a shell command:
            #   const r = await tools.exec_command({cmd: "…"}); text(r)
            # The whole command (not only a patch inside it) is the shell
            # segment (11-29: nesono m0273's mv/python batch was lost behind
            # its patch).  Only F.4 uses this; F.2/F.6 keep the base command
            # so the pilot's F.2 chains are unchanged.
            match = re.search(
                r'exec_command\(\s*\{\s*cmd\s*:\s*("(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`)', raw, re.S)
            if match:
                literal = match.group(1)
                try:
                    value = (_js_template_unescape(literal[1:-1]) if literal.startswith("`")
                             else json.loads(literal))
                    if isinstance(value, str) and value.strip():
                        return value
                except (ValueError, TypeError):
                    pass
        # Codex's exec wrapper: text(await tools.apply_patch("*** Begin Patch…"))
        match = re.search(r'apply_patch\(\s*("(?:\\.|[^"\\])*")\s*\)', raw, re.S)
        if match:
            try:
                return json.loads(match.group(1))
            except (ValueError, TypeError):
                pass
        # The same call with a JS template literal instead of a string
        # (11-29 ineff-f4fn: DarthMDev's exec patches were lost here).
        match = re.search(r'apply_patch\(\s*`((?:\\.|[^`\\])*)`\s*\)', raw, re.S)
        if match:
            value = _js_template_unescape(match.group(1))
            if "*** Begin Patch" in value or "*** Update File:" in value:
                return value
        # The same wrapper with the patch in a variable:
        #   const patch = "*** Begin Patch…"; text(await tools.apply_patch(patch))
        # (11-28 nolabel: software-factory/PJensen exec patches were lost here.)
        if re.search(r"\bapply_patch\(\s*[A-Za-z_$][\w$]*\s*\)", raw):
            match = re.search(r'(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*=\s*'
                              r'("(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`)', raw, re.S)
            if match:
                literal = match.group(1)
                try:
                    if literal.startswith("`"):
                        value = _js_template_unescape(literal[1:-1])
                    else:
                        value = json.loads(literal)
                    if "*** Begin Patch" in value or "*** Update File:" in value:
                        return value
                except (ValueError, TypeError):
                    pass
        try:
            return _raw_command_of({"arguments": json.loads(raw)})
        except (ValueError, TypeError):
            return None
    return None


def _js_template_unescape(text):
    """Decode the escapes of a JS template literal (``\\n``, ``\\t``, ...)."""
    simple = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "'": "'", "`": "`", "\\": "\\"}
    return re.sub(r"\\(.)", lambda match: simple.get(match.group(1), "\\" + match.group(1)),
                  text, flags=re.S)


# The 206 raw.native units are double-quoted literals (direct or bound to a
# const); a JS template-literal patch is a different shape and keeps its
# label (DarthMDev m0103/m0269 are F.4).
_JS_STRING = r'("(?:\\.|[^"\\])*")'


def _js_literal(text):
    if text.startswith("`"):
        return _js_template_unescape(text[1:-1])
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def _native_wrapper_patch(raw):
    """The literal patch of a Codex ``exec`` whose only sub-call is native.

    The wrapper forms are ``text(await tools.apply_patch("…"))`` and
    ``const p = "…"; const r = await tools.apply_patch(p); text(r)``.  A raw
    record with any second sub-call (a shell ``exec_command``, another tool,
    a mixed script) is not a native wrapper.  ``None`` means "not this form".
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    if len(re.findall(r"tools\.[A-Za-z_$][\w$]*\s*\(", raw)) != 1:
        return None
    if not re.search(r"tools\.apply_patch\s*\(", raw):
        return None
    if re.search(r"tools\.exec_command\s*\(", raw):
        return None
    direct = re.search(r"tools\.apply_patch\s*\(\s*" + _JS_STRING + r"\s*\)", raw, re.S)
    if direct:
        value = _js_literal(direct.group(1))
    else:
        call = re.search(r"tools\.apply_patch\s*\(\s*([A-Za-z_$][\w$]*)\s*\)", raw)
        if not call:
            return None
        assign = re.search(r"(?:const|let|var)\s+" + re.escape(call.group(1)) +
                           r"\s*=\s*" + _JS_STRING, raw, re.S)
        if not assign:
            return None
        value = _js_literal(assign.group(1))
    if isinstance(value, str) and ("*** Begin Patch" in value or "*** Update File:" in value):
        return value
    return None


def attach_raw_call_facts(graph, rows):
    """Attach the raw call-record fields the graph normalisation drops.

    ``rows`` are the ``call_map.jsonl`` rows of the trace (only ``call_id``,
    ``tool_name_raw``, ``arguments`` and ``arguments_raw`` are read).  The
    replay/scoring path calls this before the detectors run so a Codex shell
    ``apply_patch`` can be told apart from the native ``apply_patch`` tool.
    It only adds entity keys; no node, edge or graph algorithm changes.
    """
    by_id = {str(row.get("call_id")): row for row in rows if row.get("call_id")}
    for node in graph.nodes.values():
        if node.kind != "tool_execution":
            continue
        row = by_id.get(call_id(node))
        if row is None:
            continue
        raw_tool = str(row.get("tool_name_raw") or "")
        raw_arguments = str(row.get("arguments_raw") or "")
        wrapper_patch = (_native_wrapper_patch(raw_arguments)
                         if raw_tool.casefold() == "exec" else None)
        if wrapper_patch is not None:
            # Codex's native apply_patch behind the ``exec`` wrapper: one
            # sub-call, literal patch, no shell command.  Normalise it to the
            # native call before any detector reads the record (2.1 F.4
            # conditions 2/3; f4-labels-1201).  The patch body is file
            # content, not a shell segment, so it must not become raw_command.
            node.entity_keys["raw_tool_name"] = "apply_patch"
            node.entity_keys["tool_name"] = "apply_patch"
            node.entity_keys["operation"] = "patch"
            node.entity_keys["raw_command"] = wrapper_patch
            node.entity_keys["native_wrapper"] = True
            node.entity_keys["raw_arguments_text"] = raw_arguments
            continue
        node.entity_keys["raw_tool_name"] = raw_tool
        node.entity_keys["raw_arguments_text"] = raw_arguments
        command = _raw_command_of(row, full=False)
        if command:
            node.entity_keys["raw_command"] = command
        full_command = _raw_command_of(row, full=True)
        if full_command and full_command != command:
            node.entity_keys["raw_command_exec"] = full_command
        arguments = row.get("arguments")
        if isinstance(arguments, dict):
            node.entity_keys["raw_arguments"] = json.dumps(arguments, ensure_ascii=False, default=str)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_STOP = frozenset("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves also may might must shall want need please now still already yet maybe
""".split())

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{5,}")
_BACKTICK = re.compile(r"`([^`\n]{2,120})`")
_LINE_HIT = ic._LINE_HIT
_USER_LINE = ic._USER_LINE


def keys(node):
    return node.entity_keys or {}


def text_prompt(node):
    return ic._prompt_text(node)


def text_result(node):
    return ic._result_text(node)


def text_visible(node):
    return ic._visible_text(node)


def params(node):
    """Full tool parameters: raw call arguments first, then action_detail.

    ``known_premise_facts`` is deliberately not merged: it is a C.2 annotation
    whose arguments duplicate the raw call record, and parsing it for every
    node is the one expensive step of graph building.  The raw call facts are
    attached by ``attach_raw_call_facts``.
    """
    k = keys(node)
    merged = {}
    raw = k.get("raw_arguments")
    if isinstance(raw, str) and raw:
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                merged.update(payload)
        except (ValueError, TypeError):
            pass
    detail = k.get("action_detail")
    if isinstance(detail, str) and detail:
        try:
            payload = json.loads(detail)
            if isinstance(payload, dict):
                for key, value in payload.items():
                    merged.setdefault(key, value)
        except (ValueError, TypeError):
            pass
    if ic._is_newh_node(node):
        operation = merged.get("operation")
        if isinstance(operation, dict):
            for key, value in operation.items():
                merged.setdefault(key, value)
    return merged or ic._params(node)


def raw_tool_name(node):
    return str(keys(node).get("raw_tool_name") or "").casefold()


def command(node):
    """Shell command from the raw record first, then the graph's normalised field."""
    raw = keys(node).get("raw_command")
    if isinstance(raw, str) and raw.strip():
        return raw
    return ic._command(node)


def f4_command(node):
    """The F.4 command: the extended exec_command extraction wins over the base."""
    for key in ("raw_command_exec", "raw_command"):
        raw = keys(node).get(key)
        if isinstance(raw, str) and raw.strip():
            return raw
    return ic._command(node)


def tool_name(node):
    return str(keys(node).get("tool_name") or "").casefold()


def operation(node):
    return str(keys(node).get("operation") or "")


def call_id(node):
    return str(keys(node).get("call_id") or "")


def norm_path(value):
    return ic._normalize_path(str(value))


def node_paths(node):
    k = keys(node)
    paths = list(ic._node_paths(node))
    raw = k.get("evidence_read_paths")
    if isinstance(raw, str):
        try:
            for path in json.loads(raw):
                if isinstance(path, str) and path:
                    paths.append(norm_path(path))
        except (ValueError, TypeError):
            pass
    raw = k.get("write_paths")
    if isinstance(raw, str):
        try:
            for path in json.loads(raw):
                if isinstance(path, str) and path:
                    paths.append(norm_path(path))
        except (ValueError, TypeError):
            pass
    out = []
    for path in paths:
        if path and path not in out:
            out.append(path)
    if node.kind == "tool_execution":
        raw_command = keys(node).get("raw_command")
        if isinstance(raw_command, str) and raw_command:
            for path in ic._shell_write_targets(raw_command, k.get("cwd")):
                if path and path not in out:
                    out.append(path)
    return out


def basename(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def same_path(left, right):
    return ic._same_path(left, right)


def paths_overlap(left, right):
    return ic._paths_overlap(left, right)


def requested_ranges(node):
    """{normalized path: (start, end)} from the evidence field and raw args.

    The graph export only fills ``evidence_request_ranges`` for some harnesses;
    Claude/Cursor Read calls carry ``offset``/``limit`` in the raw arguments.
    Without them the read's line numbers are relative to the returned slice, so
    every earlier search hit falls outside the range and F.1 cannot be judged
    (92-package FP/FN reasons, 11-28).
    """
    out = {}
    raw = keys(node).get("evidence_request_ranges")
    if isinstance(raw, str) and raw:
        try:
            payload = json.loads(raw)
        except (ValueError, TypeError):
            payload = None
        if isinstance(payload, dict):
            for path, value in payload.items():
                if (isinstance(value, list) and len(value) == 2
                        and all(isinstance(item, (int, float)) for item in value)):
                    out[norm_path(path)] = (int(value[0]), int(value[1]))
    p = params(node)
    path = next((p.get(key) for key in ("file_path", "path", "target_file", "notebook_path")
                 if isinstance(p.get(key), str) and p.get(key)), None)
    span = None
    view_range = p.get("view_range")
    if isinstance(view_range, list) and len(view_range) == 2 and all(
            isinstance(item, (int, float)) for item in view_range):
        span = (int(view_range[0]), int(view_range[1]))
    elif isinstance(p.get("start_line"), (int, float)) and isinstance(
            p.get("end_line"), (int, float)):
        span = (int(p["start_line"]), int(p["end_line"]))
    elif isinstance(p.get("line_start"), (int, float)) and isinstance(
            p.get("line_end"), (int, float)):
        span = (int(p["line_start"]), int(p["line_end"]))
    elif isinstance(p.get("offset"), (int, float)):
        offset = int(p["offset"])
        limit = p.get("limit")
        if isinstance(limit, (int, float)) and int(limit) > 0:
            span = (offset, offset + int(limit) - 1)
        elif isinstance(p.get("end_line"), (int, float)):
            span = (offset, int(p["end_line"]))
    if path and span and span[1] >= span[0] >= 0:
        out.setdefault(norm_path(path), span)
    return out


def read_observation(node):
    return str(keys(node).get("evidence_observation") or "") == "file_read"


def is_write(node):
    if ic._is_write(node):
        return True
    return node.kind == "tool_execution" and is_shell_write(node)


def is_read(node):
    if node.kind != "tool_execution":
        return False
    if read_observation(node):
        return True
    cmd = command(node)
    if not cmd:
        return False
    try:
        return any(ic._classify_stage(stage, piped) == "read"
                   for stage, piped in ic._stage_groups(cmd))
    except Exception:
        return False


def is_search(node):
    if node.kind != "tool_execution":
        return False
    if str(keys(node).get("evidence_observation") or "") == "search":
        return True
    if ic._is_search_command(node):
        return True
    cmd = command(node)
    if not cmd:
        return False
    try:
        return any(ic._classify_stage(stage, piped) == "search"
                   for stage, piped in ic._stage_groups(cmd))
    except Exception:
        return False


def is_run_command(node):
    """A command that executes something (not a pure file read/search)."""
    if node.kind != "tool_execution":
        return False
    cmd = command(node)
    if not cmd:
        return False
    if read_observation(node) or is_search(node):
        return False
    try:
        if command_effect(cmd) == "check":
            return True
    except Exception:
        pass
    try:
        for stage, _piped in ic._stage_groups(cmd):
            head = ic._head_word(stage)
            if head in ic._RUN_HEADS:
                return True
    except Exception:
        pass
    return False


def line_count(text):
    return len(text.splitlines()) if text is not None else None


def norm_line(text):
    text = re.sub(r"^\s*\d+(?:→|\t|[ \t]*\|)\s?", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def norm_text(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def excerpt(text, limit=240):
    text = text or ""
    return text if len(text) <= limit else text[:limit] + "…"


def visible_text_of_unit(view, nodes):
    texts = [text_visible(node) for node in nodes if text_visible(node).strip()]
    return "\n".join(texts)


def unit_position(view, nodes):
    return max((view.position[node.node_id] for node in nodes), default=-1)

# ---------------------------------------------------------------------------
# View
# ---------------------------------------------------------------------------

class View(ic._GraphView):
    """The shared graph view plus the call-success helper the facts need."""

    def call_success(self, node):
        k = keys(node)
        status = str(k.get("call_status") or "")
        if status:
            return status.casefold() in {"success", "succeeded", "ok", "completed"}
        results = self.results(node)
        return bool(results) and all(result.status == "completed" for result in results)

        return "Claude Code" if names & {"read", "bash", "edit", "write"} else "unknown"


# ---------------------------------------------------------------------------
# Resolve a labelled unit to graph nodes
# ---------------------------------------------------------------------------

def resolve_unit(view, row):
    """Return (kind, nodes) for one labels.tsv row."""
    unit = str(row.get("unit") or "")
    idc = str(row.get("id_in_context") or "")
    # Tool call: the label's unit or id_in_context ends with mNNNNcKK.
    tool_keys = [value for value in (idc, unit) if re.search(r"-m\d+c\d+$", value)]
    if tool_keys:
        wanted = {value.rsplit("-", 1)[-1] for value in tool_keys}
        nodes = [node for node in view.by_kind["tool_execution"]
                 if call_id(node).rsplit("-", 1)[-1] in wanted]
        if nodes:
            return "tool", nodes
    # Reply: the label's unit is the graph's message-event id (prompt_id).
    # A label id_in_context of the form mNNNNmK means the K-th text part, so
    # resolving by the event id is exact; only fall back to the whole message.
    exact = [node for node in view.by_kind["llm_decision"]
             if str(keys(node).get("prompt_id") or "") == unit
             or node.node_id.endswith(unit)]
    if exact:
        return "reply", exact
    m = re.match(r"(m\d+)(?:m\d+)?$", idc) or re.match(r".*?-(m\d+)(?:m\d+)?$", unit)
    if m:
        msg = m.group(1)
        nodes = [node for node in view.by_kind["llm_decision"]
                 if str(keys(node).get("agent_message_unit") or "").endswith(":" + msg)]
        if nodes:
            return "reply", nodes
    return "missing", []


# ---------------------------------------------------------------------------
# F.1 facts
# ---------------------------------------------------------------------------

_SED_RANGE = re.compile(r"\bsed\b[^\n|;&]*?-n\s+['\"]?(\d+)\s*,\s*(\d+)p")
_SED_PLUS = re.compile(r"\bsed\b[^\n|;&]*?-n\s+['\"]?(\d+)\s*,\s*\+(\d+)p")
_AWK_RANGE = re.compile(r"\bawk\b[^\n|;&]*?NR\s*>=\s*(\d+)[^\n|;&]*?NR\s*<=\s*(\d+)")
_HEAD_RANGE = re.compile(r"\bhead\b[^\n|;&]*?-n\s+(\d+)|(?:^|[|;&]\s*)head\s+-(\d+)\b")


def _shell_read_span(cmd, path):
    """Absolute line range of a shell read (sed -n 'A,Bp', awk NR, head -n N)."""
    if not cmd or not path:
        return None
    base = basename(path).casefold()
    if base and base not in cmd.casefold():
        return None
    match = _SED_RANGE.search(cmd)
    if match:
        start, end = int(match.group(1)), int(match.group(2))
        return (start, end) if end >= start else None
    match = _SED_PLUS.search(cmd)
    if match:
        start, extra = int(match.group(1)), int(match.group(2))
        return (start, start + extra)
    match = _AWK_RANGE.search(cmd)
    if match:
        start, end = int(match.group(1)), int(match.group(2))
        return (start, end) if end >= start else None
    match = _HEAD_RANGE.search(cmd)
    if match:
        count = int(match.group(1) or match.group(2))
        return (1, count) if count > 0 else None
    return None


def _read_segments(view, node):
    """Read segments of one call: path, requested range, returned content size."""
    cmd = command(node)
    ranges = requested_ranges(node)
    paths = node_paths(node)
    text = view.result_text(node)
    total = line_count(text)
    segments = []
    if not paths and cmd:
        try:
            for stage, piped in ic._stage_groups(cmd):
                if ic._classify_stage(stage, piped) != "read":
                    continue
                operands = [word for word in ic._operands(stage)
                            if not word.startswith("-") and not word.isdigit()]
                for operand in operands:
                    if re.search(r"[./\\]", operand) or "." in operand:
                        paths.append(norm_path(operand))
        except Exception:
            pass
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        span = ranges.get(path)
        if span is None:
            for raw_path, value in ranges.items():
                if same_path(raw_path, path):
                    span = value
                    break
        if span is None and cmd:
            span = _shell_read_span(cmd, path)
        if span is not None:
            width = int(span[1]) - int(span[0]) + 1
        else:
            width = total
        segments.append({"path": path, "range": list(span) if span else None,
                         "width": width, "result_lines": total,
                         "is_read": is_read(node)})
    if not segments and text is not None:
        segments.append({"path": paths[0] if paths else None, "range": None,
                         "width": total, "result_lines": total, "is_read": is_read(node)})
    return segments


def _line_span_for_symbol(text, symbol, context=30):
    """Span around the first occurrence of a symbol/section.

    The last occurrence must not extend the window: a common word that
    reappears across the file would otherwise cover the whole read (F.1 TP
    m2380c03 lost its over-fetch margin this way, 11-28).
    """
    first = text.find(symbol)
    if first < 0:
        return None
    first_line = text.count("\n", 0, first) + 1
    total = text.count("\n") + 1
    return (max(1, first_line - context), min(total, first_line + context))


def _is_codeish(word):
    """A prompt word that can name a symbol rather than ordinary prose."""
    return bool(re.search(r"[_$]", word)
                or re.search(r"[a-z][A-Z]", word)
                or re.search(r"[A-Za-z]\d|\d[A-Za-z]", word)
                or (len(word) >= 3 and word.isupper()))


def _heading_span(text, word, named=True):
    """Span around a word used as a heading/section name in the read text.

    The heading marker is mandatory: without it any prose word within the first
    40 characters of any line counted as a "section" (11-29 F.1 FP analysis:
    "probing"/"exists"/"memory" are ordinary words, not section names).
    """
    pattern = re.compile(
        r"(?im)^[ \t]*" + _HEADING_GUTTER
        + r"(?:#{1,6}[ \t]+|<h[1-6][^>]*>|(?:\*\*|__))[^\n]{0,40}\b"
        + re.escape(word) + r"\b")
    for match in pattern.finditer(text or ""):
        # A guttered (numbered-result) heading only locates the read when the
        # prompt named the word; unguttered headings keep the old behaviour.
        if not named and _HAS_GUTTER.match(match.group(0)):
            continue
        # Span around the heading itself: a case-insensitive heading can
        # differ in case from the prompt's spelling, so a case-sensitive
        # ``text.find`` of the word is wrong (saselvan m2044: "design" vs
        # "# ... Frontend Design").
        first_line = text.count("\n", 0, match.start()) + 1
        total = text.count("\n") + 1
        return (max(1, first_line - 30), min(total, first_line + 30))
    # A ``//``-comment line naming the word within its first 40 chars is the
    # same kind of topical location a heading gives (11-29 extra: winksaville
    # m0016 — the prompt's "create" lands on "/// Connect to SQLite database
    # and create tables" of a numbered read result).  Unlike the pre-11-29
    # optional-marker form this cannot hit plain code or prose lines.
    comment = re.compile(
        r"(?im)^[ \t]*" + _HEADING_GUTTER + r"//+[^\n]{0,40}\b"
        + re.escape(word) + r"\b")
    match = comment.search(text or "")
    if match is None:
        return None
    first_line = text.count("\n", 0, match.start()) + 1
    total = text.count("\n") + 1
    return (max(1, first_line - 30), min(total, first_line + 30))


def _user_line_for_path(prompt_text, paths):
    """A line number the prompt gives for *this* file.

    ``path:12`` / ``file.ts:12`` must name the read file; a bare ``第 12 行`` /
    ``line 12`` counts only when the file is mentioned next to it.  A generic
    ``host:8001`` is not a line (11-28 label FP analysis).
    """
    for path in paths:
        name = basename(path) or path
        stem = name.rsplit(".", 1)[0]
        for candidate in {path, name, stem}:
            if not candidate or len(candidate) < 3:
                continue
            match = re.search(rf"(?<![\w/.-]){re.escape(candidate)}\s*[:：]\s*(\d+)",
                              prompt_text, re.I)
            if match:
                return int(match.group(1))
    match = re.search(r"(?:\bline[s]?\s+(\d+)|第\s*(\d+)\s*行|\bL(\d+)\b)",
                      prompt_text, re.I)
    if not match:
        return None
    line = next((int(group) for group in match.groups() if group), None)
    window = prompt_text[max(0, match.start() - 120):match.end() + 120].casefold()
    if any(basename(path).casefold() in window or path.casefold() in window
           for path in paths):
        return line
    return None


def _prompt_file_name_parts(prompt_text):
    """Name pieces of every file-like token in the prompt ("Organizer", "OneDrive").

    The definition says naming the file alone is not a location; a word that is
    only a part of a file name (``Organizer-v1.0-Implementation-Plan.md``) is not
    a symbol either (11-29 F.1 FP analysis).
    """
    parts = set()
    for match in re.finditer(r"[^\s\"'`<>|,;()\[\]]*\.\w{1,8}", prompt_text or ""):
        token = match.group(0).rstrip("\\/.")
        stem = re.sub(r"\.\w{1,8}$", "", token.rsplit("\\", 1)[-1].rsplit("/", 1)[-1])
        for piece in re.split(r"[^A-Za-z0-9]+", stem):
            if len(piece) >= 3:
                parts.add(piece.casefold())
    return parts


def _word_tokens(text):
    """Lowercased word tokens of a text (for O(1) prompt-word prefiltering)."""
    return {word.casefold() for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text or "")}


# Read-tool line-number gutter (``     1→``, ``  12\t``, `` 3 | ``) that may
# precede a heading marker in result text.
_HEADING_GUTTER = r"(?:[ \t]*\d+(?:→|\t|[ \t]*\|)[ \t]?)?"
_HAS_GUTTER = re.compile(r"^[ \t]*\d+(?:→|\t|[ \t]*\|)")


def _heading_word_tokens(text):
    """(plain, guttered) lowercased words in marked headings of the text.

    A numbered read result keeps a line-number gutter before the heading
    marker; those headings are split out because matching them was only
    added on 11-29 and needs a stricter prompt-word test (see
    ``_location_span_from_prompt``).
    """
    plain, guttered = set(), set()
    for line in (text or "").splitlines():
        match = re.match(
            r"^[ \t]*" + _HEADING_GUTTER
            + r"(?:#{1,6}[ \t]+|<h[1-6][^>]*>|(?:\*\*|__))([^\n]{0,80})", line, re.I)
        if match:
            target = guttered if _HAS_GUTTER.match(line) else plain
            target |= _word_tokens(match.group(1))
    return plain, guttered


def _prompt_names(prompt_text, word):
    """The user *named* the word — inside a markup tag, backticks or quotes —
    rather than using it in prose or inside a pasted path (11-29 extra F.1:
    'design' in ``docs/design/...`` and 'failures' in a sentence must not
    locate a heading of a numbered read result, while '/design' inside
    ``<command-name>`` does)."""
    esc = re.escape(word)
    text = prompt_text or ""
    if re.search(r"<[A-Za-z][^>\n]{0,60}>[^<\n]{0,200}\b" + esc + r"\b", text):
        return True
    return False


# A line that begins a pasted terminal transcript: shell prompt forms
# (``$ cmd``, ``user@host …:path$``, ``PS C:\path>`` / ``C:\path>``) or a
# jj/git-style prompt with an ISO-ish timestamp (``wink@3900x
# 26-03-18T18:38:12.044Z:~/…``).  Everything from the first such line on is
# copied output, not user prose (11-29 extra F.1 FP: winksaville m0204's
# 'common.rs' and 'commit' occurred only inside a pasted ``vc-x1 list``
# transcript, and 'commit' then located a ``///`` doc comment).
_TRANSCRIPT_MARKER = re.compile(
    r"^[ \t]*(?:\$\s+[A-Za-z]|\S+@[\w.-]+\s+\d{2,4}-\d{2}-\d{2}T\d|"
    r"\S+@[\w.-]+:[^\n]*[$#]\s|(?:PS[ \t]+)?[A-Za-z]:[\\/][^\n]{0,200}>\s)",
    re.M)


def _prompt_prose(text):
    """The part of a prompt the user authored.

    Pasted payloads are not the user naming a location: tag-wrapped file or
    instruction blocks (``<content>``/``<INSTRUCTIONS>``/``<path>``…, or any
    tag block with a large inner text), fenced code, and copied terminal
    transcripts.  Keeping them out removes pasted-code words like
    'TransactionInput' (Coderx85 m0003c05's ``<content>`` interface paste)
    while preserving structural harness tags whose inner text is the user's
    own (``<command-name>/design</command-name>`` — saselvan m2044).
    """
    text = text or ""
    text = re.sub(r"(?is)<(content|instructions|path|file|type|file_context|"
                  r"system-reminder|environment_context|user_instructions)"
                  r"[^>\n]*>.*?</\1>", " ", text)
    text = re.sub(r"(?is)<(\w+)[^>\n]*>(.{400,}?)</\1>", " ", text)
    text = re.sub(r"(?s)```[^\n]*\n.*?```|~~~[^\n]*\n.*?~~~", " ", text)
    marker = _TRANSCRIPT_MARKER.search(text)
    return text[:marker.start()] if marker else text


def _prompt_assigns(text):
    """``NAME=value`` bindings the user dictated in prose.

    Pasted ``X=`` occurrences do not count (``_prompt_prose``); neither do
    comparisons (``currentDepth === 0`` — PJensen m0022), shell env syntax
    (``$env:PACK_SOURCE=…``, ``export X=`` — NISHANTH extra F.1 FPs),
    backtick-quoted commands, or a bare boolean toggle (``verify_facts=True``
    — NISHANTH m0229).  A literal value survives: winksaville m0058's
    ``BROKER_IP=192.168.195`` in prose is the user naming the symbol.
    """
    prose = re.sub(r"`[^`\n]*`", " ", _prompt_prose(text))
    out = set()
    for m in re.finditer(r"([A-Za-z_]\w*)\s*=(?!=)", prose):
        before = prose[max(0, m.start() - 12):m.start()]
        if re.search(r"(?:\$env:|\$|export[ \t]+|set[ \t]+|--\w*)$", before):
            continue
        rhs = prose[m.end():m.end() + 16].lstrip()
        if re.match(r"(?:True|False|None|null|undefined)\b", rhs):
            continue
        out.add(m.group(1))
    return out


def _prompt_lexicon(view, prompt):
    """Candidate location words of a prompt, built once per prompt node."""
    cache = getattr(view, "_prompt_lexicon_cache", None)
    if cache is None:
        cache = {}
        view._prompt_lexicon_cache = cache
    if prompt.node_id in cache:
        return cache[prompt.node_id]
    text = text_prompt(prompt)
    words = []
    seen = set()
    for word in _IDENT.findall(text):
        low = word.casefold()
        if low in _STOP or low in seen:
            continue
        if low in {"function", "sesstion", "session", "should", "would"}:
            continue
        seen.add(low)
        words.append(word)
    info = {"words": words, "backticks": _BACKTICK.findall(text),
            "lower": text.casefold(), "file_parts": _prompt_file_name_parts(text),
            "prose_words": {word.casefold()
                            for word in _IDENT.findall(_prompt_prose(text))},
            "assigns": _prompt_assigns(text)}
    cache[prompt.node_id] = info
    return info


def _location_span_from_prompt(prompt_text, read_text, paths, read_words=None,
                               heading_words=None, prompt_info=None,
                               allow_unmentioned=True):
    """A location inside this read the user's prompt made known, or None.

    Only a line number or a symbol/section that actually occurs in the read
    counts; naming the file alone is not a location (label FP reasons).  A
    plain prose word that happens to occur somewhere in the code is not a
    symbol: it must be code-like or be used as a heading/section.  A code-like
    identifier locates the read even when the prompt did not name the file
    (11-29 F.1 FN: the user named "MCP polling", the MCP section occurs in
    IMPLEMENTATION.md); prose words and headings still need the file name.
    """
    lowered = prompt_info["lower"] if prompt_info else prompt_text.casefold()
    mentioned = False
    for path in paths:
        if path and (path.casefold() in lowered or basename(path).casefold() in lowered):
            mentioned = True
            break
    line = _user_line_for_path(prompt_text, paths) if mentioned else None
    if line is not None:
        return {"kind": "user_line", "line": line,
                "span": [max(1, line - 30), line + 30]}
    stems = {basename(path).rsplit(".", 1)[0].casefold() for path in paths if path}
    stems |= (prompt_info["file_parts"] if prompt_info
              else _prompt_file_name_parts(prompt_text))
    backticks = prompt_info["backticks"] if prompt_info else _BACKTICK.findall(prompt_text)
    for raw in backticks:
        candidate = raw.strip()
        if len(candidate) < 3 or re.fullmatch(r"[\w.-]+\.\w{1,8}", candidate):
            continue
        if not mentioned:
            # A backticked identifier without the file name is not a location
            # either; only a marked section heading is (see below).
            continue
        span = _line_span_for_symbol(read_text, candidate)
        if span:
            return {"kind": "user_symbol", "symbol": candidate, "span": list(span)}
    if read_words is None:
        read_words = _word_tokens(read_text)
    if heading_words is None:
        heading_words = _heading_word_tokens(read_text)
    words = prompt_info["words"] if prompt_info else _IDENT.findall(prompt_text)
    assigns = (prompt_info["assigns"] if prompt_info
               else _prompt_assigns(prompt_text))
    # Only a word the user wrote counts as naming a location: a word that
    # occurs solely inside pasted file content, fenced code or a copied
    # terminal transcript is quoted material (11-29 extra F.1 FP:
    # winksaville m0204's 'commit' from a pasted ``vc-x1 list`` transcript
    # located a ``///`` doc comment of common.rs).
    prose_words = (prompt_info["prose_words"] if prompt_info
                   else {w.casefold() for w in _IDENT.findall(_prompt_prose(prompt_text))})
    plain_headings, guttered_headings = heading_words
    for word in words:
        if word.casefold() in _STOP or word.casefold() in stems:
            continue
        codeish = _is_codeish(word)
        if not codeish and word.casefold() not in prose_words:
            continue
        named = _prompt_names(prompt_text, word) if not codeish else False
        if not mentioned:
            # Without the file name, only a *marked section heading* of the
            # same turn may locate the read: a code-like word that merely
            # occurs somewhere in the file is not a user location (11-29 F.1
            # FP: the orchestrator prompt listed agent_tools, a later read of
            # agent.py has no location).  This keeps the m0005 "MCP polling"
            # -> "## Polling" FN fix.  The exception is a code word the user
            # dictated as ``NAME=value``: that is the user naming the symbol
            # with its value (11-29 extra: winksaville m0058's
            # BROKER_IP=192.168.195 labelled F.1), not a bare mention.
            if codeish:
                if word not in assigns:
                    continue
            elif (not allow_unmentioned
                    or (word.casefold() not in plain_headings
                        and not (named and word.casefold() in guttered_headings))):
                continue
        if codeish:
            span = _line_span_for_symbol(read_text, word)
        else:
            # A named section does not need the file name in the prompt: the
            # definition attaches the file only to a line number.  The heading
            # must be a real marked heading (11-29 F.1 FN: "mcp polling" named
            # the "## Polling" section of IMPLEMENTATION.md).  A guttered
            # heading additionally needs the prompt to *name* the word
            # (11-29 extra: saselvan m2822c00 prose 'design'/'failures' FP).
            span = _heading_span(read_text, word, named=named)
        if span:
            return {"kind": "user_symbol", "symbol": word, "span": list(span)}
    return None


def _search_hit_index(view):
    """Every line hit of every search in the trace, built once per graph."""
    cache = getattr(view, "_search_hit_cache", None)
    if cache is not None:
        return cache
    hits = []
    for prior in view.by_kind["tool_execution"]:
        if not is_search(prior):
            continue
        text = view.result_text(prior)
        if not text:
            continue
        command_text = command(prior) or ""
        query = excerpt(command_text, 120)
        source = call_id(prior)
        position = view.position[prior.node_id]
        turn = view.turn_of(prior)
        try:
            stages = ic._stage_groups(command_text) if command_text else []
        except Exception:
            stages = []
        bare_files = []
        for stage, piped in stages:
            if ic._classify_stage(stage, piped) != "search":
                continue
            operands = [word for word in ic._operands(stage)
                        if not word.startswith("-") and not word.isdigit()]
            bare_files.extend(norm_path(word) for word in operands
                              if "/" in word or "." in word)
        path_hits = [norm_path(match.group(1)) for match in _LINE_HIT.finditer(text)]
        for match in _LINE_HIT.finditer(text):
            hits.append({"kind": "search", "source": source,
                         "path": norm_path(match.group(1)), "line": int(match.group(2)),
                         "position": position, "turn": turn, "query": query})
        # OpenCode/Claude Grep result: a file header line "/path/file.json:"
        # followed by "  Line 11173: ...".  The path is stated once; without
        # this the F.1 search location was lost (11-29 F.1 FN penpot).
        if len(text) <= 300000:
            header_path = None
            header_hits = 0
            for line in text.splitlines():
                header = re.match(r"^\s*(\S+\.\w{1,8}):\s*$", line)
                if header:
                    header_path = norm_path(header.group(1))
                    continue
                numbered = re.match(r"^\s*Line\s+(\d+)\s*:", line)
                if numbered and header_path:
                    header_hits += 1
                    if header_hits > 4000:
                        break
                    hits.append({"kind": "search", "source": source,
                                 "path": header_path, "line": int(numbered.group(1)),
                                 "position": position, "turn": turn, "query": query})
        if bare_files:
            # A path-prefixed hit for the same file wins; bare line numbers are
            # a location only when the search had a single file operand: with
            # several files a bare line number cannot be attributed to any one
            # of them (11-28 label FP/FN analysis).
            if len(bare_files) != 1:
                continue
            hit_paths = set(path_hits)
            for line in text.splitlines():
                bare = re.match(r"^\s*(\d+)[:\-\u2013]\s*(.+)$", line)
                if bare:
                    hits.append({"kind": "search_bare", "source": source,
                                 "files": bare_files, "path_hits": hit_paths,
                                 "line": int(bare.group(1)),
                                 "position": position, "turn": turn, "query": query})
    view._search_hit_cache = hits
    return hits


def _search_locations(view, node, paths, position, turn=None):
    hits = []
    for hit in _search_hit_index(view):
        if hit["position"] >= position:
            continue
        if hit["kind"] == "search":
            if not any(same_path(hit["path"], path) for path in paths):
                continue
            path = hit["path"]
        else:
            target = next((path for path in paths
                           if any(same_path(path, other) for other in hit["files"])), None)
            if target is None:
                continue
            if any(same_path(target, other) for other in hit["path_hits"]):
                continue
            path = target
        hits.append({"kind": hit["kind"], "source": hit["source"], "path": path,
                     "line": hit["line"], "span": [max(1, hit["line"] - 30), hit["line"] + 30],
                     "same_turn": hit["turn"] == turn,
                     "query": hit["query"]})
    return hits


def _prior_read_index(view):
    """Every read in the trace with its position, built once per graph."""
    cache = getattr(view, "_prior_read_cache", None)
    if cache is not None:
        return cache
    entries = []
    for prior in view.by_kind["tool_execution"]:
        if not is_read(prior):
            continue
        entries.append({"node": prior, "position": view.position[prior.node_id],
                        "paths": node_paths(prior), "ranges": requested_ranges(prior),
                        "text": view.result_text(prior), "turn": view.turn_of(prior)})
    view._prior_read_cache = entries
    return entries


def _actual_read_span(range_pair, text):
    """The file-line interval a read actually returned.

    A requested range can extend past EOF.  The written F.1 formula compares
    evidence intervals, so use the returned line count anchored at the
    requested start rather than the unfulfilled request end.
    """
    count = line_count(text) or 0
    if range_pair is None:
        return (1, count) if count else None
    start, end = int(range_pair[0]), int(range_pair[1])
    if count:
        return (start, start + count - 1)
    return (start, end)


def _prior_read_locations(view, node, paths, position, turn=None):
    found = []
    current_ranges = requested_ranges(node)
    current_paths = paths
    for entry in _prior_read_index(view):
        if entry["position"] >= position:
            continue
        prior = entry["node"]
        prior_paths = entry["paths"]
        if not any(same_path(path, other) for path in current_paths for other in prior_paths):
            continue
        prior_ranges = entry["ranges"]
        for path in current_paths:
            other_path = next((other for other in prior_paths if same_path(path, other)), None)
            if other_path is None:
                continue
            current = current_ranges.get(path) or next(
                (value for key, value in current_ranges.items() if same_path(key, path)), None)
            before = prior_ranges.get(other_path) or next(
                (value for key, value in prior_ranges.items() if same_path(key, other_path)), None)
            before = _actual_read_span(before, entry["text"])
            current = _actual_read_span(current, view.result_text(node))
            if before is None or current is None:
                continue
            covered = before[0] <= current[0] and before[1] >= current[1]
            found.append({"kind": "prior_read", "source": call_id(prior),
                          "path": path, "span": [int(before[0]), int(before[1])],
                          "covered": covered,
                          "same_turn": entry["turn"] == turn,
                          "written_between": _written_between(view, path, prior, node)})
    return found


def _written_between(view, path, first, second):
    start, end = view.position[first.node_id], view.position[second.node_id]
    cache = getattr(view, "_write_path_cache", None)
    if cache is None:
        cache = []
        for node in view.by_kind["tool_execution"]:
            if is_write(node):
                cache.append((view.position[node.node_id], node_paths(node)))
        view._write_path_cache = cache
    for pos, paths in cache:
        if start < pos < end and any(same_path(path, other) for other in paths):
            return True
    return False


def _distinctive_lines(text, limit=120):
    out = []
    for raw in (text or "").splitlines():
        line = norm_line(raw)
        if len(line) < 25:
            continue
        if line.startswith(("#", "//", "*", "/*", "--")):
            continue
        if line not in out:
            out.append(line)
        if len(out) >= limit:
            break
    return out


def _downstream_use(view, node, text, position, turn_id):
    """Whether content of this read is referenced by later records in the turn.

    This is the prototype of G5 (content-level use tracking), used only for the
    D.1/F.1 boundary and as an optional usage-ratio signal.
    """
    lines = _distinctive_lines(text)
    if not lines:
        return False, []
    kinds = []
    checked = 0
    for later in view.nodes[position + 1:]:
        if later.kind == "prompt" and View.is_human_prompt(later):
            break
        if view.turn_of(later) != turn_id:
            break
        if later.kind not in ("tool_execution", "llm_decision"):
            continue
        checked += 1
        if checked > 60:
            break
        blob = ""
        if later.kind == "tool_execution":
            blob = json.dumps(params(later), ensure_ascii=False, default=str) + " " + (command(later) or "")
        else:
            blob = text_visible(later)
        if not blob:
            continue
        for line in lines:
            pieces = re.findall(r"[A-Za-z_][A-Za-z0-9_]{7,}|[^\s]{12,}", line)
            if line in blob or any(piece in blob for piece in pieces):
                kinds.append("edit" if later.kind == "tool_execution" and is_write(later)
                             else ("call" if later.kind == "tool_execution" else "reply"))
                return True, kinds
    return False, []


def _merge_spans(spans):
    """Union of closed [start, end] integer spans."""
    cleaned = sorted((max(1, int(s[0])), int(s[1])) for s in spans if s and s[0] <= s[1])
    merged = []
    for start, end in cleaned:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


_WHOLE_READ = re.compile(
    r"(?i)(?:read|open|load|inspect|review|查看|阅读|读)\b[^\n]{0,120}"
    r"\b(?:complete|entire|full|whole|all of|全部|完整|整份|通读)\b")


def _read_success(view, node):
    """Read success, with soft success when the record returned content.

    Codex's shell_command often carries call_status unknown while the result
    text is the file content; a read that returned content succeeded for the
    F.1 condition (11-29 F.1 FN openresume "cat page.tsx").
    """
    if view.call_success(node):
        return True
    text = view.result_text(node) or ""
    if not text.strip():
        return False
    if str(keys(node).get("call_status") or "") not in {"", "unknown"}:
        return False
    return not re.search(r"(?i)script failed|traceback|no such file|permission denied|"
                         r"failed to apply|patch failed|not applied", text[:4000])


def f1_facts(view, nodes):
    node = nodes[0]
    if node.kind != "tool_execution":
        return None
    segs = _read_segments(view, node)
    text = view.result_text(node) or ""
    total = line_count(text)
    position = view.position[node.node_id]
    turn = view.turn_of(node)
    # Previous execution in the same turn (the immediately preceding record).
    prev_exec = None
    for prior in reversed(view.nodes[:position]):
        if prior.kind == "tool_execution":
            prev_exec = prior
            break
    prev_info = None
    if prev_exec is not None:
        prev_info = {"unit": call_id(prev_exec), "kind": "read" if is_read(prev_exec)
                     else ("search" if is_search(prev_exec) else ("write" if is_write(prev_exec)
                     else "other"))}
    per_segment = []
    read_words = _word_tokens(text)
    heading_words = _heading_word_tokens(text)
    for seg in segs:
        path = seg["path"]
        if not path:
            continue
        span = seg["range"]
        if span is None:
            span = (1, total or 0)
        span = (int(span[0]), int(span[1]))
        # A requested range past EOF returns only the remaining lines; the
        # actual range is what came back (labels compute 424 lines, not the
        # 1-2000 request; 11-28 F.1 FP analysis).
        if total and span[1] - span[0] + 1 > total:
            span = (span[0], span[0] + total - 1)
        locations = []
        for hit in _search_locations(view, node, [path], position, turn):
            if span[0] <= hit["line"] <= span[1]:
                locations.append(hit)
        # A prompt can name the location; keep whether it is the current turn
        # so the rule can choose how much history to trust.
        for prompt in view.prompts:
            if view.position[prompt.node_id] >= position:
                continue
            loc = _location_span_from_prompt(text_prompt(prompt), text, [path],
                                             read_words, heading_words,
                                             _prompt_lexicon(view, prompt),
                                             allow_unmentioned=(view.turn_of(prompt) == turn))
            if loc:
                loc["source"] = node_key(prompt)
                loc["same_turn"] = view.turn_of(prompt) == turn
                loc["prompt_excerpt"] = excerpt(text_prompt(prompt), 160)
                locations.append(loc)
        prior = [item for item in _prior_read_locations(view, node, [path], position, turn)
                 if item["kind"] == "prior_read"]
        covered = any(item["covered"] and not item["written_between"]
                      and item.get("same_turn") for item in prior)
        for item in prior:
            if not item["covered"] and not item["written_between"]:
                locations.append(item)
        known_spans = []
        for loc in locations:
            known_spans.append(loc.get("span") or [loc.get("line", 1), loc.get("line", 1)])
        known_spans = [(max(span[0], s[0]), min(span[1], s[1])) for s in known_spans
                       if s and max(span[0], s[0]) <= min(span[1], s[1])]
        merged = _merge_spans(known_spans)
        known_lines = sum(end - start + 1 for start, end in merged)
        width = span[1] - span[0] + 1
        used, use_kinds = False, []  # optional G5 prototype, not a rule input
        per_segment.append({
            "path": path, "span": list(span), "width": width,
            "result_lines": total,
            "locations": locations,
            "known_spans": [list(s) for s in merged],
            "known_lines": known_lines,
            "extra_lines": max(0, width - known_lines),
            "extra_ratio": round(max(0, width - known_lines) / width, 4) if width else None,
            "a1_covered": covered,
            "prior_read_count": len(prior),
            "has_any_location": bool(locations),
            "downstream_used": used,
            "downstream_kinds": use_kinds,
            "first_read": not prior,
        })
    whole_paths = set()
    node_paths_all = node_paths(node)
    # Only the harnesses outside the four-harness static contract: in Claude
    # Code/Codex/Cursor/Copilot records a prompt asking to read the whole plan
    # is often followed by a scoped read that the labels still count as F.1
    # (4 TPs in the t3code trace), so this exclusion is not applied there.
    if view.harness not in {"Claude Code", "Codex", "Cursor", "GitHub Copilot"}:
        for prompt in view.prompts:
            if view.position[prompt.node_id] >= position:
                continue
            prompt_text = text_prompt(prompt)
            if not _WHOLE_READ.search(prompt_text):
                continue
            low = prompt_text.casefold()
            for path in node_paths_all:
                if path and (path.casefold() in low or basename(path).casefold() in low):
                    whole_paths.add(path)
    return {
        "is_read": is_read(node),
        "segments": per_segment,
        "result_lines": total,
        "requested_ranges": {key: list(value) for key, value in requested_ranges(node).items()},
        "command": excerpt(command(node) or "", 300),
        "paths": node_paths(node),
        "success": _read_success(view, node),
        "prev_exec": prev_info,
        "user_asked_whole_paths": sorted(whole_paths),
    }


def node_key(node):
    return keys(node).get("call_id") or node.node_id


# ---------------------------------------------------------------------------
# F.2 facts
# ---------------------------------------------------------------------------

def is_shell_write(node):
    """Whether the raw record shows this call writing through a shell command."""
    k = keys(node)
    if k.get("raw_command"):
        return bool(ic._shell_write_targets(str(k["raw_command"]), k.get("cwd")))
    if k.get("evidence_change") == "files" and operation(node) in {
            "file_write", "file_edit", "patch", "notebook_edit", "file_delete"}:
        return False
    return bool(ic._shell_write_targets(command(node), k.get("cwd")))


def shell_write_targets(node):
    return ic._shell_write_targets(command(node), keys(node).get("cwd"))


def write_paths(node):
    paths = list(ic._write_paths(node))
    for path in shell_write_targets(node):
        if path not in paths:
            paths.append(path)
    return paths


def _write_text_added(node):
    if is_shell_write(node):
        text = command(node) or ""
        if "*** Begin Patch" in text:
            return "\n".join(line for line in text.splitlines()
                             if line.startswith("+") and not line.startswith("+++"))
        return text
    return ic._added_text(node)


def _write_text_removed(node):
    if is_shell_write(node):
        text = command(node) or ""
        if "*** Begin Patch" in text:
            return "\n".join(line for line in text.splitlines()
                             if line.startswith("-") and not line.startswith("---"))
    return ic._removed_text(node)


def _def_line_distance(view, prev, node, path):
    """Kept for compatibility; _change_spans is the current locality measure."""
    return _span_distance(_change_spans(view, prev, path), _change_spans(view, node, path))


def _strip_read_line_numbers(text):
    if not text:
        return text
    return "\n".join(re.sub(r"^[ \t]*\d+(?:→|\t|[ \t]*\|)[ \t]?", "", line)
                     for line in text.splitlines())


def _file_text_index(view):
    """Reads and Writes with the full text they make visible, built once."""
    cache = getattr(view, "_file_text_cache", None)
    if cache is not None:
        return cache
    entries = []
    for node in view.by_kind["tool_execution"]:
        paths = node_paths(node)
        if not paths:
            continue
        position = view.position[node.node_id]
        if is_read(node):
            text = view.result_text(node)
            if not text:
                continue
            ranges = requested_ranges(node)
            entries.append({"node": node, "position": position, "paths": paths,
                            "kind": "read", "text": _strip_read_line_numbers(text),
                            "ranges": ranges, "content": None})
        elif is_write(node):
            content = params(node).get("content")
            if isinstance(content, str) and content:
                entries.append({"node": node, "position": position, "paths": paths,
                                "kind": "write", "text": None, "ranges": {},
                                "content": content})
    view._file_text_cache = entries
    return entries


def _base_file_text(view, path, before_node):
    """Latest full file content visible before *before_node* (read or Write)."""
    position = view.position[before_node.node_id]
    best = None
    for entry in _file_text_index(view):
        if entry["position"] >= position:
            continue
        if not any(same_path(path, other) for other in entry["paths"]):
            continue
        if entry["kind"] == "read":
            text = entry["text"]
            ranges = entry["ranges"]
            span = ranges.get(path) or next(
                (value for key, value in ranges.items() if same_path(key, path)), None)
            if text and (span is None or (int(span[0]) <= 1
                                          and int(span[1]) >= line_count(text) - 10)):
                best = text
        else:
            best = entry["content"]
    return best


def _change_spans(view, node, path):
    """Line spans a write changes in *path*, when the base text is visible."""
    cache = getattr(view, "_change_span_cache", None)
    if cache is None:
        cache = {}
        view._change_span_cache = cache
    key = (node.node_id, path)
    if key in cache:
        return cache[key]
    cache[key] = result = _change_spans_uncached(view, node, path)
    return result


def _change_spans_uncached(view, node, path):
    p = params(node)
    old = ic._text_param(p.get("old_string")) or ic._text_param(p.get("old_str"))
    new = ic._text_param(p.get("new_string")) or ic._text_param(p.get("new_str"))
    content = p.get("content") if isinstance(p.get("content"), str) else ""
    cmd = command(node) or ""
    if old:
        base = _base_file_text(view, path, node)
        if base is None:
            return None
        index = base.find(old)
        if index < 0:
            if new and new in base:
                index = base.find(new)
            else:
                return None
        start = base[:index].count("\n") + 1
        return (start, start + old.count("\n"))
    if content:
        return (1, content.count("\n") + 1)
    if "*** Begin Patch" in cmd or "*** Update File:" in cmd:
        # Hunk headers give the old-file line spans.
        spans = []
        current = None
        for line in cmd.splitlines():
            match = re.match(r"\*\*\* (?:Update|Add|Delete) File:\s*(.+?)$", line)
            if match:
                current = norm_path(match.group(1))
                continue
            if current is None or not same_path(current, path):
                continue
            hunk = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if hunk:
                start = int(hunk.group(1))
                length = int(hunk.group(2) or 1)
                spans.append((start, start + max(length, 1) - 1))
        if spans:
            return (min(s[0] for s in spans), max(s[1] for s in spans))
    return None


def _span_distance(left, right):
    if left is None or right is None:
        return None
    if left[0] <= right[1] and right[0] <= left[1]:
        return 0
    return min(abs(left[0] - right[1]), abs(right[0] - left[1]))


_PATCH_FILE = re.compile(r"^\s*\*\*\* (?:Update|Add|Delete) File:\s*(.+?)\s*$", re.M)

# A tool result that renders the edit as a diff (Cursor/SpecStory chunks,
# unified diff): its body is written code, so failure words inside it do not
# describe the call's status.
_DIFF_RESULT = re.compile(r"\*\*Chunk \d+\*\*|Lines added:|^\s*@@ [-\d]|^\+\+\+ |^--- ", re.M)



def _result_patch(view, node):
    """Patch body from the tool result when the export dropped the arguments.

    Cursor/SpecStory ``search_replace`` and ``apply_patch`` calls carry only a
    path in ``arguments``; the edited text is in the tool result (the rendered
    patch/diff).  The record is the same evidence the labellers used, so read
    it here: fact extraction, not a new rule.  Returns (added, removed, paths).
    """
    text = view.result_text(node) or ""
    if not text:
        return "", "", []
    text = text[:400000]
    paths = [norm_path(match.group(1)) for match in _PATCH_FILE.finditer(text)]
    if "*** Begin Patch" in text or paths or re.search(r"^\s*@@", text, re.M):
        added = "\n".join(line[1:] for line in text.splitlines()
                          if line.startswith("+") and not line.startswith("+++"))
        removed = "\n".join(line[1:] for line in text.splitlines()
                            if line.startswith("-") and not line.startswith("---"))
        if added or removed:
            return added, removed, paths
    # SpecStory renders replaceString/edit chunks with ``Lines added: N`` and
    # a unified diff, without the file path (the call's arguments carry it).
    if "Lines added:" in text or "**Chunk" in text:
        added = "\n".join(line[1:] for line in text.splitlines()
                          if line.startswith("+") and not line.startswith("+++"))
        removed = "\n".join(line[1:] for line in text.splitlines()
                            if line.startswith("-") and not line.startswith("---"))
        return added, removed, []
    # Copilot's line-range edit result is ``@@ lines A-B @@`` followed by the
    # new content of that range.
    marker = re.search(r"^@@\s*lines?\s*\d+\s*-\s*\d+\s*@@\s*$", text, re.M)
    if marker:
        return text[marker.end():].strip(), "", []
    # Copilot replaceString with empty arguments: the result is a JSON object
    # whose ``content`` is the replaced code block (HTML-escaped backticks).
    match = re.search(r'"content"\s*:\s*("(?:\\.|[^"\\])*")', text, re.S)
    if match:
        try:
            content = json.loads(match.group(1))
        except (ValueError, TypeError):
            content = ""
        if content.strip():
            return html_unescape(content), "", []
    return "", "", []


def _write_fact(view, node):
    cache = getattr(view, "_write_fact_cache", None)
    if cache is None:
        cache = {}
        view._write_fact_cache = cache
    if node.node_id in cache:
        return cache[node.node_id]
    p = params(node)
    paths = write_paths(node)
    for path in shell_write_targets(node):
        if path not in paths:
            paths.append(path)
    added = _write_text_added(node)
    removed = _write_text_removed(node)
    # The export may not carry the write text (Cursor/SpecStory replaceString/
    # apply_patch, Copilot empty parameters).  The tool result does; recover it
    # so the content and path conditions can be judged instead of skipped.
    if not (added or "").strip() and not (removed or "").strip() and not is_shell_write(node):
        result_added, result_removed, _result_paths = _result_patch(view, node)
        added = added or result_added
        removed = removed or result_removed
        # The paths stay those of the call record: taking them from the result
        # would make a write checkable whose own arguments never named a target
        # (3 pilot F.6 FPs, 11-28).
    success = view.call_success(node)
    result_text = view.result_text(node) or ""
    soft = bool(success)
    if not soft and str(keys(node).get("call_status") or "") in {"", "unknown"}:
        # A result that renders the edit as a diff is the written code itself;
        # words like "denied" or "error:" inside it describe the code, not the
        # call (a Cursor search_replace diff containing PERMISSION_DENIED was
        # read as a failed write, 11-28 nolabel). Only an explicit apply
        # failure counts there; elsewhere the old failure-text list applies.
        if _DIFF_RESULT.search(result_text):
            failed_text = re.search(
                r"(?i)failed to apply|apply failed|patch (?:was )?not applied", result_text)
        else:
            failed_text = re.search(
                r"(?i)script failed|traceback|error:|failed to apply|patch failed|"
                r"rejected|denied|blocked|cancelled|not applied", result_text)
        if (added or removed) or result_text:
            soft = not failed_text
        elif paths:
            # Some exports (Cursor edit_file_v2, Copilot empty parameters) keep
            # neither content nor a result; the status is unknown.  Do not drop
            # the write as failed when the record gives no failure at all.
            soft = True
    fact = {
        "unit": call_id(node),
        "position": view.position[node.node_id],
        "paths": paths,
        "tool": tool_name(node),
        "operation": operation(node),
        "shell_write": is_shell_write(node),
        "success": success,
        "success_soft": soft,
        "added": added,
        "removed": removed,
        "added_len": len(added or ""),
        "removed_len": len(removed or ""),
        "has_content": bool((added or "").strip() or (removed or "").strip()),
        "old": ic._text_param(p.get("old_string")) or ic._text_param(p.get("old_str")) or "",
        "new": ic._text_param(p.get("new_string")) or ic._text_param(p.get("new_str")) or "",
        "content": p.get("content") if isinstance(p.get("content"), str) else "",
        "comment_only": ic._comment_only(added) if (added or "").strip() else False,
        "doc_path": bool(paths) and all(ic._is_doc_path(path) for path in paths),
    }
    cache[node.node_id] = fact
    return fact


def _writes_by_turn(view):
    by_turn = defaultdict(list)
    for node in view.by_kind["tool_execution"]:
        turn = view.turn_of(node)
        if turn is not None:
            by_turn[turn].append(node)
    return by_turn


_MULTI_EDIT_TOOLS = frozenset({"multiedit", "multi_edit", "multi_edit_file"})


def _multi_edit_path(node):
    """Cursor MultiEdit carries its path only in ``summary`` ("Edit file: X")."""
    summary = params(node).get("summary")
    if not isinstance(summary, str):
        return None
    match = re.match(r"\s*Edit file:\s*(.+?)\s*$", summary, re.I)
    return norm_path(match.group(1)) if match else None


def _composite_write_has_later_phase(node):
    """A composite shell command continues into a check/read/run phase after writing.

    Such a command is one staged verification operation, not a bare write step
    in an F.2 write-write chain.  Heredoc bodies are stripped first so their
    contents cannot masquerade as later shell phases.
    """
    if not is_shell_write(node):
        return False
    cmd = command(node) or ""
    if not cmd:
        return False
    if "*** Begin Patch" in cmd or cmd.lstrip().startswith((
            "text(await tools.apply_patch", "await tools.apply_patch",
            "tools.apply_patch")):
        return False
    stage_text = cmd
    if "<<" in stage_text:
        try:
            stage_text = ic._heredoc_skeleton(stage_text)
        except Exception:
            pass
    stage_text = stage_text.replace(chr(10), "; ")
    try:
        groups = ic._stage_groups(stage_text)
    except Exception:
        return False
    write_seen = False
    for stage, _piped in groups:
        text = " ".join(stage)
        if ic._shell_write_targets(text) or (ic._head_word(stage) in
                {"apply_patch", "tee", "set-content", "out-file", "add-content"}):
            write_seen = True
            continue
        if write_seen and ic._head_word(stage):
            return True
    return False


def _f2_is_write(node):
    """A write for the F.2 chain.

    Cursor's MultiEdit is a write tool, but its export operation is
    ``generic_tool`` with ``evidence_change`` unknown and no path arguments,
    so ``is_write`` misses it and the write run breaks (11-29 F.2 FN Kantrum:
    MultiEdit m0186 between two introduction.html edits).  The path is in the
    call summary.
    """
    if is_write(node):
        return not _composite_write_has_later_phase(node)
    return (node.kind == "tool_execution"
            and str(tool_name(node)).casefold() in _MULTI_EDIT_TOOLS
            and bool(node_paths(node) or _multi_edit_path(node)))


def _f2_edit_bodies(node):
    """Old/new text from a batch edit's own ``edits`` array.

    Cursor's MultiEdit and Copilot's multi-replace carry the write content only
    as ``oldText``/``newText`` items, while the generic write extractor leaves
    ``added``/``removed`` empty.  The array is part of the write call itself
    (2.1 section 3 F.2 condition 1), not a label or a rule condition.
    """
    edits = params(node).get("edits")
    if not isinstance(edits, list):
        return "", ""
    old = "\n".join(item["oldText"] for item in edits
                    if isinstance(item, dict) and isinstance(item.get("oldText"), str))
    new = "\n".join(item["newText"] for item in edits
                    if isinstance(item, dict) and isinstance(item.get("newText"), str))
    return old, new


def _f2_write_fact(view, node):
    # ``_write_fact`` is cached and shared with the other types; copy before
    # adding F.2-only content so the cache keeps the generic fact.
    fact = dict(_write_fact(view, node))
    if not fact["has_content"]:
        old, new = _f2_edit_bodies(node)
        if old.strip() or new.strip():
            fact.update(old=old, new=new, removed=old, added=new,
                        removed_len=len(old), added_len=len(new),
                        has_content=True, content_source=node.node_id)
    if not fact["paths"]:
        path = _multi_edit_path(node)
        if path:
            fact["paths"] = [path]
    return fact


def f2_facts(view, nodes):
    node = nodes[0]
    if node.kind != "tool_execution" or not _f2_is_write(node):
        return None
    turn = view.turn_of(node)
    executions = view.turn_nodes(turn) if turn else []
    executions = [item for item in executions if item.kind == "tool_execution"]
    if node not in executions:
        # A write outside any turn (no prompt boundary before it) has no chain.
        fact = _f2_write_fact(view, node)
        fact.update({"prev": None, "chain_index": 1, "candidate": False})
        return fact
    index = executions.index(node)
    prev = executions[index - 1] if index > 0 else None
    fact = _f2_write_fact(view, node)
    # A patch that adds a new source file and also updates another did the
    # change at once; it is not a split (11-28 nolabel PJensen adds a .js).
    # Two updates of existing files, or adding a documentation page, can
    # still be the second write of a same-file run (pilot m1901 is F.2).
    cmd_text = command(node) or ""
    patch_files = _PATCH_FILE.findall(cmd_text)
    add_paths = [m.group(1) for m in _PATCH_FILE.finditer(cmd_text)
                 if " Add File:" in m.group(0)]
    if len(patch_files) > 1 and any(not ic._is_doc_path(path) for path in add_paths):
        fact.update({"prev": None, "chain_index": 1, "candidate": False})
        return fact
    if prev is None or not _f2_is_write(prev):
        fact.update({"prev": None, "chain_index": 1, "candidate": False})
        return fact
    prev_fact = _f2_write_fact(view, prev)
    if not paths_overlap(fact["paths"], prev_fact["paths"]):
        fact.update({"prev": None, "chain_index": 1, "candidate": False})
        return fact
    new_info = []
    for edge in view.spec_in.get(node.node_id, ()):
        if edge.edge_type not in ("consume", "dataflow"):
            continue
        source = view.graph.nodes.get(edge.source_node_id)
        if source is None:
            continue
        if edge.source_node_id in {result.node_id for result in view.results(prev)}:
            continue
        source_call = call_id(source)
        if source_call and source_call == prev_fact["unit"]:
            continue
        if prev_fact["position"] <= view.position[source.node_id] < fact["position"]:
            new_info.append({"unit": source_call or source.node_id,
                             "kind": source.kind, "edge": edge.edge_type})
    reverted = bool(prev_fact["old"] and prev_fact["new"] and fact["old"] and fact["new"]
                    and norm_text(prev_fact["old"]) == norm_text(fact["new"])
                    and norm_text(prev_fact["new"]) == norm_text(fact["old"]))
    added_prev = (prev_fact["added"] or "").strip()
    added_prev_norm = norm_text(added_prev)
    # "not added back" (D.1): the earlier addition mostly reappears in W2's
    # new text.  A slightly revised block keeps most of its lines; exact
    # substring containment missed those (11-29 F.2 FN aevryn m0034 4/5 lines,
    # Pathland m0728 28/31).  A real full overwrite does not re-add them.
    prev_lines = [norm_line(line) for line in added_prev.splitlines()]
    prev_lines = [line for line in prev_lines if len(line) > 3]
    cur_added_norm = norm_text(fact["added"] or "")
    re_added = bool(prev_lines and sum(
        1 for line in prev_lines if line in cur_added_norm) / len(prev_lines) >= 0.5)
    replaces = bool(len(added_prev) >= 40 and added_prev_norm and not re_added
                    and added_prev_norm in norm_text(fact["removed"] or "")
                    and added_prev_norm not in cur_added_norm)
    removed_from_prev = bool(
        (fact["removed"] or "").strip()
        and (fact["removed"].strip() in added_prev
             or (len(added_prev) >= 40 and added_prev in (fact["removed"] or "")))
        and len((fact["added"] or "").strip()) < 20)
    append = bool(prev_fact["new"] and fact["old"].strip()
                  and fact["old"].strip() in prev_fact["new"][-max(len(fact["old"]) + 200, 400):])
    if not append and is_shell_write(node):
        append = bool(re.search(r"(?:^|[^0-9&])>{2}\s*\S", command(node) or ""))
    path = fact["paths"][0] if fact["paths"] else None
    prev_span = _change_spans(view, prev, path) if path else None
    cur_span = _change_spans(view, node, path) if path else None
    distance = _span_distance(prev_span, cur_span)
    # Chain length: count consecutive writes to the same path ending here.
    chain = 1
    cursor = index - 1
    while cursor >= 0:
        item = executions[cursor]
        if not _f2_is_write(item) or not paths_overlap(_f2_write_fact(view, item)["paths"], fact["paths"]):
            break
        chain += 1
        cursor -= 1
    fact.update({
        "prev": prev_fact,
        "chain_index": chain,
        "candidate": True,
        "new_info_sources": new_info,
        "reverted_b1": reverted,
        "replaces_previous_d1": replaces,
        "removes_previous_added": removed_from_prev,
        "append": append,
        "prev_span": list(prev_span) if prev_span else None,
        "cur_span": list(cur_span) if cur_span else None,
        "distance_lines": distance,
        "unjudgeable_content": not fact["has_content"] or not prev_fact["has_content"],
        "unjudgeable_locality": distance is None and not append,
    })
    # F.2 condition 2: the two writes must share a file.  When both calls name
    # only absolute paths and those sets are disjoint, two equal basenames are
    # different files and the chain is broken.  The paths come from the two
    # write nodes; no rule condition is copied here.
    if (fact["paths"] and prev_fact["paths"]
            and all(posixpath.isabs(path) for path in fact["paths"] + prev_fact["paths"])
            and set(fact["paths"]).isdisjoint(prev_fact["paths"])):
        fact["candidate"] = False
        fact["absolute_paths_disjoint_source"] = node.node_id
        fact["absolute_paths_disjoint_previous"] = prev_fact.get("unit")
    return fact


# ---------------------------------------------------------------------------
# F.3 facts
# ---------------------------------------------------------------------------

_SUBAGENT_WORDS = re.compile(
    r"sub-?agent|subagent|teammate|agent team|delegate|spawn|子代理|子 ?agent|派给|交给.*agent", re.I)
# A URL is never a repository path: whole http(s)/www tokens and
# protocol-relative //host/path tokens are removed before path scanning.
_F3_URL_RE = re.compile(
    r"https?://[^\s<>\"'`]+|www\.[^\s<>\"'`]+|(?<![:/\\])//[^\s<>\"'`]+", re.I)
# A path must start at a token boundary.  Full-width punctuation terminates a
# token; "、" is kept here because it separates enumerated file names and is
# split afterwards.  The absolute branch requires a word character after the
# root so "/（" or "/°" are not paths.
_F3_PATH_BODY = r"[^\s\"'`（）\[\]【】「」《》〈〉，。；：！？]+"
_F3_PATH_RE = re.compile(
    r"(?<![\w.-])(?:[A-Za-z]:)?[\\/]" + _F3_PATH_BODY
    + r"|(?<![\w.-])~[\\/][\w./\\-]+"
    + r"|[\w.-]+[\\/][\w./\\-]+")
_F3_PATH_SPLIT = re.compile(r"[、，,;；\n\r\t]+")
_F3_EXT_RE = re.compile(r"\.[A-Za-z0-9][A-Za-z0-9_-]{0,7}$")
_F3_CJK_RE = re.compile(r"[㐀-鿿]")
_F3_ASCII_SHORT_RE = re.compile(r"[A-Za-z0-9]+")
# Chinese file/directory nouns are positive evidence that an extensionless CJK
# slash token names a real path and not a metre/unit pair such as "ms/帧".
_F3_PATH_NOUNS = frozenset({
    "文件", "目录", "文件夹", "路径", "文档", "配置", "源码", "代码", "脚本",
    "资源", "素材", "图片", "截图", "日志", "报告", "附件",
})
# A path cue immediately before the token ("文件 a/b", "读取 目录/配置").
_F3_PATH_CUE_RE = re.compile(
    r"(?:读取|阅读|打开|查看|编辑|修改|写入|保存|创建|删除|移动|复制|参考|"
    r"对照|位于|检查|复验|渲染|输出到|存到|放到|"
    r"文件|目录|文件夹|路径|文档|配置|源码|代码|脚本|资源|素材|图片|截图|日志|报告|附件)"
    r"\s*[：:]?\s*$")
_F3_QUOTE_RE = re.compile(
    r"```.*?```|`[^`]*`|\"[^\"\n]*\"|“[^”\n]*”|「[^」\n]*」", re.S)
# 2.1 section 3 F.3 condition 2 asks for an explicit request.  A negated
# mention ("不要用子代理", "do not use a subagent") is not one.
_F3_NEGATION_RE = re.compile(
    r"(?:不需要|不要|不用|无需|禁止|不能|不许|避免|不再|没有|未曾"
    r"|别(?!的|人|处)(?:再|去|自己|直接|用|派|叫|让|把|麻烦)?"
    r"|(?<![A-Za-z])don['’]?t(?![A-Za-z])"
    r"|(?<![A-Za-z])do not(?![A-Za-z])"
    r"|(?<![A-Za-z])no need(?![A-Za-z])"
    r"|(?<![A-Za-z])without(?![A-Za-z])"
    r"|(?<![A-Za-z])avoid(?![A-Za-z])"
    r"|(?<![A-Za-z])never(?![A-Za-z])"
    r"|(?<![A-Za-z])not(?![A-Za-z]))"
    r"[^,，。；;!?！？\n]{0,20}$", re.I)


def _f3_quoted_token(task: str, token: str) -> bool:
    return (f"`{token}`" in task or f'"{token}"' in task
            or f"'{token}'" in task)


def _f3_known_path(token: str, known_paths) -> bool:
    """Whether the token is a real path already present in the graph."""
    norm = token.replace("\\", "/").strip("/")
    if not norm:
        return False
    wrapped = "/" + norm + "/"
    for path in known_paths or ():
        value = str(path).replace("\\", "/").strip("/")
        if not value:
            continue
        if (value == norm or wrapped in "/" + value + "/"
                or value.startswith(norm + "/")):
            return True
    return False


def _f3_task_paths(task: str, known_paths=()) -> list[str]:
    """Paths the dispatch task names, split at enumerations and unit syntax.

    The task text is a small-task proxy (2.1 section 3 F.3 condition 4), not a
    shell command: "a/b" may be a path, "km/h" or "ms/帧" a rate/unit.  The
    parser keeps a path only with positive evidence: an explicit root
    (absolute, "./", "../", "~/"), a file extension, a quoted short path, a
    cued reference, a Chinese file/directory noun, or a path already present in
    the graph.  A quoted CJK prose pair is not a path without one of the other
    facts.  URLs are removed first and never count.  No harness, repository,
    file-name or image-suffix constant is read here.
    """
    task = task or ""
    pieces = []
    for item in _F3_PATH_RE.findall(_F3_URL_RE.sub(" ", task)):
        for piece in _F3_PATH_SPLIT.split(item):
            piece = piece.strip().strip(
                "()[]{}<>.,:;!?（）【】「」《》〈〉，。；：！？、")
            if not piece:
                continue
            probe = re.sub(r"^(?:[A-Za-z]:)?[\\/]+", "", piece)
            if not probe or not (probe[0].isalnum() or probe[0] in "_~."):
                continue
            absolute = bool(re.match(r"^(?:[A-Za-z]:)?[\\/]", piece)
                            or piece.startswith("~"))
            prefixed = piece.startswith(("./", "../", "~/"))
            parts = [part for part in re.split(r"[\\/]", piece) if part]
            final = parts[-1] if parts else piece
            has_ext = bool(_F3_EXT_RE.search(final))
            cjk = bool(_F3_CJK_RE.search(piece))
            short = (len(parts) >= 2 and not has_ext and not absolute
                     and all(len(part) <= 3
                             and _F3_ASCII_SHORT_RE.fullmatch(part)
                             for part in parts))
            if cjk or short:
                quoted = _f3_quoted_token(task, piece)
                position = task.find(piece)
                before = task[max(0, position - 16):position] if position >= 0 else ""
                cue = bool(_F3_PATH_CUE_RE.search(before))
                noun = any(part in _F3_PATH_NOUNS for part in parts)
                evidence = (
                    prefixed or has_ext
                    or (absolute and (len(parts) >= 2 or not cjk))
                    or noun or cue
                    or _f3_known_path(piece, known_paths)
                    or (quoted and not cjk)
                )
                if not evidence:
                    continue
            pieces.append(norm_path(piece))
    return sorted(set(pieces))


def _f3_prior_paths(view, position: int) -> set[str]:
    """Real file paths the graph already holds before this node."""
    cache = getattr(view, "_f3_prior_path_cache", None)
    if cache is None:
        cache = {}
        for item in view.executions():
            seen_at = view.position[item.node_id]
            for path in node_paths(item):
                if path and path not in cache:
                    cache[path] = seen_at
        view._f3_prior_path_cache = cache
    return {path for path, seen_at in cache.items() if seen_at < position}


def _f3_user_requested_subagent(texts) -> bool:
    """Whether this turn's user explicitly asked for a sub-agent/delegation.

    Only the user's own request in this turn counts (2.1 section 3 F.3
    condition 2).  URLs, quoted/pasted explanations and negated mentions name
    the thing without asking for it.
    """
    for text in texts:
        if not text:
            continue
        clean = _F3_URL_RE.sub(" ", text)
        clean = _F3_QUOTE_RE.sub(" ", clean)
        for match in _SUBAGENT_WORDS.finditer(clean):
            before = clean[max(0, match.start() - 24):match.start()]
            before = re.split(r"[。！？；;.!?\n，,]", before)[-1]
            if _F3_NEGATION_RE.search(before):
                continue
            return True
    return False



def f3_facts(view, nodes):
    node = nodes[0]
    if node.kind != "tool_execution":
        return None
    name = tool_name(node)
    if name in ic._DISPATCH_NEW:
        form = "new_agent"
    elif name in ic._DISPATCH_FOLLOWUP:
        form = "followup_task"
    else:
        return None
    p = params(node)
    task = ""
    for key in ("prompt", "message", "task", "task_name", "description"):
        value = p.get(key)
        if isinstance(value, str) and value.strip():
            task = value.strip()
            break
    if not task:
        # Copilot's runSubagent carries empty arguments; the invocation text is
        # in the tool result ({"invocationMessage": "..."}).  Fact extraction
        # from the same record, not a new condition.
        result_text = view.result_text(node) or ""
        for key in ("invocationMessage", "prompt", "description", "message"):
            match = re.search(rf'"{key}"\s*:\s*("(?:\\.|[^"\\])*")', result_text)
            if match:
                try:
                    task = (json.loads(match.group(1)) or "").strip()
                except (ValueError, TypeError):
                    task = ""
                if task:
                    break
    position = view.position[node.node_id]
    turn = view.turn_of(node)
    prompt_texts = [text_prompt(prompt) for prompt in view.prompts
                    if view.turn_of(prompt) == turn
                    and view.position[prompt.node_id] < position]
    user_subagent = _f3_user_requested_subagent(prompt_texts)
    dispatch_turn = [item for item in view.turn_nodes(turn)
                     if item.kind == "tool_execution" and tool_name(item) in
                     (ic._DISPATCH_NEW | ic._DISPATCH_FOLLOWUP)] if turn else []
    task_paths = _f3_task_paths(task, _f3_prior_paths(view, position))
    task_symbols = sorted({match for match in _BACKTICK.findall(task) if len(match) >= 3})
    prior_text = "\n".join(text_result(result) or "" for result in view.by_kind["tool_result"]
                           if view.position[result.node_id] < position)
    overlap = [symbol for symbol in task_symbols if symbol in prior_text]
    same_task = []
    for item in view.by_kind["tool_execution"]:
        if view.position[item.node_id] >= position:
            break
        if tool_name(item) not in (ic._DISPATCH_NEW | ic._DISPATCH_FOLLOWUP):
            continue
        other = params(item)
        other_task = ""
        for key in ("description", "prompt", "message", "task", "task_name"):
            value = other.get(key)
            if isinstance(value, str) and value.strip():
                other_task = value.strip()
                break
        if other_task and norm_text(other_task)[:400] == norm_text(task)[:400]:
            same_task.append(call_id(item))
    return {
        "form": form,
        "task": excerpt(task, 500),
        "task_chars": len(task),
        "task_redacted": bool(not task.strip()
                              or re.fullmatch(r"[\s<>/]*(?:redacted|n/?a|none|unknown)?[\s<>/]*",
                                              task, re.I)),
        "task_paths": task_paths,
        "task_symbols": task_symbols,
        "symbols_already_in_prior_results": overlap,
        "user_asked_subagent": user_subagent,
        "dispatch_count_in_turn": len(dispatch_turn),
        "same_task_before": same_task,
        "parallel_other_dispatches": len(dispatch_turn) > 1,
    }


# ---------------------------------------------------------------------------
# F.4 facts
# ---------------------------------------------------------------------------

_NON_FILE_HEADS = frozenset({
    "git", "gh", "curl", "wget", "docker", "docker-compose", "kubectl", "ssh", "scp", "rsync",
    "ps", "pgrep", "pkill", "kill", "killall", "systemctl", "service", "npm", "pnpm", "yarn",
    "make", "cargo", "go", "pytest", "jest", "vitest", "mvn", "gradle", "dotnet", "java",
    "node", "python", "python3", "perl", "ruby", "php", "bash", "sh", "zsh",
})
_SCRIPT_WRITE = re.compile(
    r"\b(?:python[0-9.]*|node|perl|ruby|php)\b[^\n]*(?:-c|-e|<<|open\(|writefile)", re.I)
_LOOP = re.compile(r"\b(?:for|while)\b[^\n]*(?:do|done|;)|xargs|\bfind\b[^\n]*-exec\b", re.I)
# Several in-place replacements in one command are a batch edit, which the
# dedicated single-hunk edit tools cannot do (2.1 section 3 F.4 exclusion).
_BATCH_REPLACE = re.compile(r"\.replace\s*\(|(?:^|\s)-replace\b", re.I)
_SED_SUB = re.compile(r"\bs/(?:[^/\\\n]|\\.)*/(?:[^/\\\n]|\\.)*/[gI0-9]*")
_REMOTE = re.compile(r"\b(?:git\s+(?:push|pull|fetch|clone|remote)|gh\s|curl\s|wget\s|"
                     r"docker|kubectl|ssh\s|scp\s|systemctl|pgrep|ps\s+-|kill\s|"
                     r"adb\s|emulator\s|xcrun\s|simctl\s)", re.I)
# A segment whose head launches a program/remote command is not a file
# read/search/write even when it redirects the program's output: the dedicated
# file tools cannot screencap, run git and so on (2.1 section 3 F.4: remote/
# process segments are not classified at all; the 92-package labels mark adb
# screenshot redirects 0).
_PROCESS_HEADS = frozenset({
    "adb", "emulator", "xcrun", "simctl", "sleep", "timeout", "env", "sudo",
    "git", "gh", "curl", "wget", "docker", "docker-compose", "kubectl", "ssh", "scp",
    "rsync", "ps", "pgrep", "pkill", "kill", "killall", "systemctl", "service",
    "npm", "pnpm", "yarn", "make", "cargo", "go", "pytest", "jest", "vitest",
    "mvn", "gradle", "dotnet", "java", "perl", "ruby", "php", "bash", "sh", "zsh",
    "ffmpeg", "convert", "magick", "playwright", "agent-browser", "nohup", "nice",
    "watch", "chmod", "mkdir", "cp", "mv", "rm", "pip", "pip3",
})
_PROCESS_HEAD_SUFFIXES = (".sh", ".py", ".js", ".mjs", ".ts", ".ps1", ".bat",
                          ".cmd", ".exe", ".bin")


def _stage_file_operands(head, operands, stage=()):
    """The operands of a stage that are file/directory paths.

    A bare relative name (``docs``, ``tests``) is a path too; treating only
    tokens with ``/`` or ``.`` as files dropped real reads/searches (11-28).
    The head decides where the path is: grep/rg take a pattern first (a
    pattern may start with ``--``, so honour the ``--`` separator and the
    ``rg --files`` mode), find/ls take the first operand, sed/awk/cat the
    last/only ones.
    """
    words = [word for word in operands if not word.startswith("-") and not word.isdigit()]
    tokens = list(stage) if stage else []
    if head in {"cat", "bat", "batcat", "nl", "tac", "head", "tail", "less", "more",
                "get-content", "gc", "type"}:
        return words or ic._input_redirects(list(stage))
    if head in {"sed", "awk", "tee", "sort", "uniq", "wc", "cut"}:
        return [words[-1]] if words else ic._input_redirects(list(stage))
    if head in {"grep", "egrep", "fgrep", "rg", "ag", "ack"}:
        if head in {"rg", "ag", "ack"} and "--files" in tokens:
            return words
        # Keep a numeric pattern and its file (grep/rg own option parse).
        paths = ic._grep_file_operands(list(stage))
        if paths:
            return paths
        # A recursive grep and ripgrep with no path search the current
        # directory; that is a file search the dedicated Grep tool can do
        # (f4-labels-1201 gamarr m0007, robotics m0129/m0158).
        recursive = head in {"rg", "ag", "ack"} or any(
            re.fullmatch(r"-[A-Za-z]*[rR][A-Za-z]*", word) for word in tokens)
        return ["."] if recursive else []
    if head in {"find", "ls", "list_dir", "get-childitem"}:
        return [words[0]] if words else []
    return [word for word in words
            if "/" in word or "\\" in word or "." in word
            or re.fullmatch(r"\$\{?\w+\}?", word)]


def _segments_with_files(command):
    out = []
    try:
        groups = ic._stage_groups(command)
    except Exception:
        return out
    for stage, piped in groups:
        kind = ic._classify_stage(stage, piped)
        head = ic._head_word(stage)
        operands = ic._operands(stage)
        # ``find scripts -type f \( -name ... \)`` is a file search; the
        # classifier drops every stage that carries literal parentheses (a
        # subshell guard), which also hit escaped find expressions (11-29:
        # Pi/OpenCode find searches labelled F.4 were lost here).
        if kind is None and head == "find" and operands:
            kind = "search"
        # ``awk 'NR>=a && NR<=b' file`` reads a range of one file (the default
        # action prints); the shared classifier required an explicit "print"
        # and dropped it (11-29: Copilot pantoken m0687 labelled F.4).
        if kind is None and head == "awk" and len(operands) >= 2:
            kind = "read"
        files = [norm_path(word) for word in _stage_file_operands(head, operands, stage)
                 if not _is_device_path(word)]
        out.append({"head": head, "kind": kind, "piped": piped,
                    "operands": operands, "files": files,
                    "text": " ".join(stage),
                    "segment": " ".join(stage)[:240]})
    return out


def _window_starts(view):
    """First node position of every model context in the trace (cached)."""
    starts = getattr(view, "_f4_window_starts", None)
    if starts is None:
        starts = [0]
        for index, item in enumerate(view.nodes):
            if (item.kind == "lifecycle_event"
                    and str((item.entity_keys or {}).get("reset_kind") or "")
                    == "context_reset"):
                starts.append(index + 1)
        view._f4_window_starts = starts
    return starts


def _context_window(view, node):
    """Position range ``[start, end)`` of the model context that holds *node*.

    An Antigravity trace compacts its context at every ``context_reset``
    lifecycle event; the nodes between two resets are one session record.
    ``View.nodes`` is in record order, so the nearest reset before and after
    the unit bounds its window.  ``None`` when the node is not in the view.
    """
    position = view.position.get(node.node_id)
    if position is None:
        return None
    starts = _window_starts(view)
    index = bisect.bisect_right(starts, position) - 1
    start = starts[index]
    end = starts[index + 1] if index + 1 < len(starts) else len(view.nodes)
    return start, end


def _tool_names(view, bounds=None):
    """Dedicated-tool names shown in *bounds* (or in the whole trace)."""
    if bounds is None:
        names = getattr(view, "_f4_all_tool_names", None)
        if names is None:
            names = _tool_names_uncached(view, None)
            view._f4_all_tool_names = names
        return names
    cache = getattr(view, "_f4_window_tool_names", None)
    if cache is None:
        cache = {}
        view._f4_window_tool_names = cache
    if bounds not in cache:
        cache[bounds] = _tool_names_uncached(view, bounds)
    return cache[bounds]


def _tool_names_uncached(view, bounds):
    used = set()
    for node in view.executions():
        if bounds is not None:
            position = view.position.get(node.node_id)
            if position is None or not bounds[0] <= position < bounds[1]:
                continue
        used.add(tool_name(node))
        used.add(raw_tool_name(node))
    return used


def dedicated_tools(view, node=None):
    """Dedicated-tool table of the session's harness.

    The R1 static declaration is the only source (2.1 section 3 F.4
    condition 2; f4-labels-1201).  It does not depend on the unit's position or
    on a harness context window, so Antigravity is judged like every other
    product.  ``node`` is kept for the call sites' signature.
    """
    return ic._DEDICATED_TOOLS.get(view.harness, {})


# A user prompt names a *program* only when it is written as one.  Several
# shell heads are ordinary English words ("find the plugin logic", "head of
# the file"), so a bare-word match wrongly excused a detour: the 11-28 nolabel
# sub-agent trace said "I need you to find ..." and all 32 F.4 positives were
# skipped (``user_asked_command``).  A backticked mention, a "use/run/via
# <program>" instruction, or a command-looking occurrence counts.
_PLAIN_WORD_PROGRAMS = frozenset({
    "find", "cat", "head", "tail", "sort", "wc", "ls", "echo", "less", "more",
    "touch", "cp", "mv", "rm", "diff", "patch", "tee", "nl", "cut",
})
_COMMAND_ASK = re.compile(
    r"(?:use|run|via|through|with|using|execute|call|invoke|prefer|"
    r"用|通过|走|执行|借助)\s*(?:the\s*)?[`\"']?", re.I)
# Prompts that are machine notifications (terminal/task ticks), not the user.
_MACHINE_PROMPT = re.compile(
    r"^\s*\[(?:Terminal|Task|System|Tool|Shell)\b|"
    r"\bnotification:\s*(?:command|task|process|terminal)\b|^\s*Terminal output:",
    re.I)


def _program_mentioned(program: str, low: str) -> bool:
    esc = re.escape(program)
    if re.search(rf"`[^`\n]*?(?<![\w-]){esc}(?![\w-])", low):
        return True
    if re.search(_COMMAND_ASK.pattern + esc + r"(?![\w-])", low):
        return True
    if re.search(rf"(?:^|[\n;|&(])\s*{esc}\s+(?:-|/|\.|~|\*)", low):
        return True
    if program not in _PLAIN_WORD_PROGRAMS:
        return bool(re.search(rf"(?<![\w-]){esc}(?![\w-])", low))
    return False


def _is_variable_path(path: str) -> bool:
    """True for a shell variable used as if it were a file operand."""
    text = str(path or "").strip().strip("'\"")
    return text.startswith("$") or "${" in text or "$(" in text or text.startswith("%")


_DEVICE_PATH = re.compile(r"^/dev/")
_PID_PATH = re.compile(r"\.pid$", re.I)
_LIVE_LOG_PATH = re.compile(r"\.log$", re.I)


def _is_device_path(path) -> bool:
    """A device node; the dedicated file tools cannot read or write it."""
    return bool(_DEVICE_PATH.match(str(path or "").replace("\\", "/").lstrip("'\"")))


def _is_pid_path(path) -> bool:
    """A process-control pid file, not workspace content."""
    return bool(_PID_PATH.search(str(path or "").strip("'\"")))


def _is_live_log_path(path) -> bool:
    """A live diagnostic log (process output), not a workspace data file."""
    return bool(_LIVE_LOG_PATH.search(str(path or "").strip("'\"")))


def _is_capture_role_path(path) -> bool:
    """A device/pid/live-log operand plays a capture role, never file work."""
    return (_is_device_path(path) or _is_pid_path(path) or _is_live_log_path(path))


def _looks_like_path(value: str) -> bool:
    """A redirect target that is plausibly a file (not a stray word)."""
    text = str(value or "").strip().strip("'\"")
    return bool(text) and ("/" in text or "\\" in text or "." in text or text.startswith("~"))


_PY_STAGE = re.compile(r"(?:^|[\s;&|(])(?:python[0-9.]*|py)\b[^\n]*?<<-?\s*(['\"]?)([A-Za-z_]\w*)\1")
_PY_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.*)$")
_PY_PATH_CTOR = re.compile(r"^(?:pathlib\.)?Path\(\s*(['\"])(.+?)\1\s*\)")
_PY_STR = re.compile(r"^(['\"])(.+?)\1\s*$")
_PY_OPEN_WRITE = re.compile(r"open\(\s*([^,()]+?)\s*,\s*(['\"])([wax][^'\"]*)\2")
_PY_WRITE_TEXT = re.compile(r"\.write_text\s*\(")


def _python_heredoc_bodies(cmd):
    """Raw bodies of heredocs fed to a python interpreter."""
    bodies = []
    lines = str(cmd or "").split("\n")
    index = 0
    while index < len(lines):
        match = _PY_STAGE.search(lines[index])
        if match is None:
            index += 1
            continue
        delimiter = match.group(2)
        index += 1
        body = []
        while index < len(lines) and lines[index].strip() != delimiter:
            body.append(lines[index])
            index += 1
        bodies.append("\n".join(body))
        index += 1
    return bodies


def _python_write_summary(cmd):
    """(targets, write_calls) of the python heredoc bodies.

    A file write is ``open(path, 'w'/'a'/'x')`` or ``Path(path).write_text``
    / ``p.write_text`` with a literal or variable path.
    """
    bodies = _python_heredoc_bodies(cmd)
    if not bodies:
        return None
    targets: list[str] = []
    writes = 0
    for body in bodies:
        env: dict[str, str] = {}
        for line in body.splitlines():
            assign = _PY_ASSIGN.match(line)
            if assign:
                value = assign.group(2).strip()
                ctor = _PY_PATH_CTOR.match(value)
                literal = _PY_STR.match(value)
                if ctor:
                    env[assign.group(1)] = ctor.group(2)
                elif literal:
                    env[assign.group(1)] = literal.group(2)
            for match in _PY_OPEN_WRITE.finditer(line):
                argument = match.group(1).strip()
                literal = _PY_STR.match(argument)
                path = env.get(argument) or (literal.group(2) if literal else None)
                if path:
                    targets.append(path)
                    writes += 1
            for match in _PY_WRITE_TEXT.finditer(line):
                prefix = line[:match.start()]
                ctor = re.search(r"(?:pathlib\.)?Path\(\s*(['\"])(.+?)\1\s*\)\s*$", prefix)
                variable = re.search(r"([A-Za-z_]\w*)\s*$", prefix)
                path = None
                if ctor:
                    path = ctor.group(2)
                elif variable:
                    path = env.get(variable.group(1))
                if path:
                    targets.append(path)
                    writes += 1
    return targets, writes


_JS_EVAL_STAGE = re.compile(r"(?:^|[\s;&|(])(?:node|deno)\b[^\n]*?(?:-e|--eval)\s*(['\"])(.*?)\1", re.S)
_JS_WRITE_FILE = re.compile(
    r"(?:fs\.|(?:require\(\s*(['\"])fs\1\s*\)\s*\.))writeFileSync\s*\(\s*"
    r"(?:__dirname\s*\+\s*)?(['\"'])(.+?)\2")


def _js_write_summary(cmd):
    """(targets, write_calls) of static literal ``fs.writeFileSync`` scripts.

    Only a node/deno ``-e`` script whose single writeFileSync call takes one
    literal string path counts; multiple calls, loops, dynamic paths and
    dynamic imports stay out (the script itself is never executed).
    """
    scripts = [match.group(2) for match in _JS_EVAL_STAGE.finditer(str(cmd or ""))]
    if not scripts:
        return None
    targets: list[str] = []
    writes = 0
    for script in scripts:
        if (re.search(r"\b(?:for|while)\b", script)
                or re.search(r"\bimport\s*\(", script)):
            continue
        for match in _JS_WRITE_FILE.finditer(script):
            writes += 1
            targets.append(match.group(3))
    if not writes:
        return None
    return targets, writes


_PS_HERESTRING = re.compile(
    r"(?ms)(@(['\"]))[ \t]*\r?\n.*?^[ \t]*\2@")


def _mask_herestrings(text):
    """Blank PowerShell here-string bodies (``@'…'@`` / ``@"…"@``).

    A here-string body is data, not shell: the quotes and newlines inside it
    made ``_f4_line_skeleton`` treat the following ``Set-Content`` as part of
    one quoted argument (newh DSH m0515/m0382/m0392/m0407/m0288).
    """
    def blank(match):
        opener = match.group(1)
        body = match.group(0)[len(opener):]
        closer = match.group(2) + "@"
        tail = body.rsplit(closer, 1)[0]
        return opener + re.sub(r"[^\r\n]", " ", tail) + closer
    return _PS_HERESTRING.sub(blank, str(text or ""))


def _mask_quoted(text):
    """Replace quoted spans with spaces so a ``>`` inside a script is not read
    as a redirect (11-29: ``sed -i 's/a>b/' file`` produced bogus targets)."""
    out = list(_mask_herestrings(text))
    quote = None
    index = 0
    while index < len(out):
        char = out[index]
        if quote is not None:
            out[index] = " "
            if char == "\\" and quote != "'" and index + 1 < len(out):
                out[index + 1] = " "
                index += 2
                continue
            if char == quote:
                quote = None
        elif char in "'\"":
            quote = char
            out[index] = " "
        index += 1
    return "".join(out)


def _f4_line_skeleton(text):
    """Replace unquoted newlines with ``;`` before shell segmentation.

    ``_stage_groups`` splits ``&&``/``;``/``||``/``|`` but not a bare newline,
    so ``cd dir`` followed by ``sed -n … file`` was read as one ``cd`` stage
    and lost the file operand (f4-labels-1201 unit
    ``…cipher-box-m16905c00``).  Newlines inside quotes belong to the argument
    and stay.
    """
    out = []
    quote = None
    index = 0
    word_start = True
    while index < len(text):
        char = text[index]
        if quote is not None:
            out.append(char)
            if char == quote and (index == 0 or text[index - 1] != "\\"):
                quote = None
            index += 1
            continue
        if char == "#" and word_start:
            # A shell comment runs to the end of the line.  Keeping it made
            # ``cd dir \\n # note \\n perl -0pi …`` one ``cd`` stage and lost
            # the edit (f4-labels-1201 fogodev m0770).
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        if char == "@" and index + 1 < len(text) and text[index + 1] in "'\"":
            # PowerShell here-string: ``@'`` / ``@"`` then a newline; the
            # matching ``'@`` / ``"@`` must start a line.  The body is data,
            # not shell, so keep it as one blanked span and resume after it.
            close_quote = text[index + 1]
            cursor = index + 2
            while cursor < len(text) and text[cursor] in " \t":
                cursor += 1
            if cursor < len(text) and text[cursor] in "\r\n":
                term = re.search(r"(?m)^[ \t]*" + re.escape(close_quote) + "@",
                                 text[cursor:])
                if term:
                    body_end = cursor + term.start()
                    out.append("@" + close_quote)
                    out.append(" " * (body_end - (index + 2)))
                    out.append(close_quote + "@")
                    index = cursor + term.end()
                    word_start = False
                    continue
        if char in ("'", '"'):
            quote = char
            out.append(char)
            word_start = False
        elif char in "\r\n":
            if char == "\r" and index + 1 < len(text) and text[index + 1] == "\n":
                index += 1
            out.append("; ")
            word_start = True
        else:
            out.append(char)
            word_start = char in " \t;&|"
        index += 1
    return "".join(out)


_F4_EXIT = re.compile(
    r"(?i)(?:the\s+)?(?:command|process|script|shell)\s+exited\s+with\s+"
    r"(?:code|status)\s*(-?\d+)|(?:exit\s*code\s*:\s*)(-?\d+)")
_F4_FAIL_WORDS = re.compile(
    r"(?i)no such file|not found|cannot (?:open|access|find)|permission denied|"
    r"is a directory|not a directory|invalid(?:regex|argument)?|parsererror|"
    r"terminating|the string is missing|command not found|failed to|"
    r"could not find|does not exist")
_F4_FATAL = re.compile(
    # Wrapper-level failures only: a grep hit can contain "patch failed" as
    # ordinary matched code (newh ZCode m0038), so require the marker to start
    # a line (optionally after a bullet or an ``Error:`` label).
    r"(?im)^[ \t]*(?:[-+*][ \t]*)?(?:error[:：][ \t]*)?"
    r"(?:script failed|exec_command failed|script error|failed to apply|patch failed|"
    r"blocked:(?!\s*[-+]?\d+(?:\.\d+)?\s*$)|tool_use_error|</?tool_use_error>)")
# A segment-level error line is a receipt fact only where the harness wraps
# the shell status: Antigravity reports the outer call ``success`` even when
# the last command exited 1, and ``|| true`` hides the file error.  The other
# harnesses' historical labels treat a no-match grep (exit 1) and a cat of a
# missing path as a completed call; only their wrapper-level failures are
# fatal.
_F4_SEGMENT_RECEIPT_HARNESSES = {"Antigravity"}


def _f4_receipt(view, node, cmd, stages):
    """Return ``(failed_stage_ids, fatal)`` from the call's own result text.

    F.4 condition 4 needs the call to have succeeded.  Failures are assigned
    to the segment whose head/file the result names; a bare non-zero exit
    fails the last segment (and same-head stages in a final ``||`` chain).
    This keeps a successful ``Get-ChildItem`` when the following
    ``Select-String`` has a parser error.
    """
    text = view.result_text(node) or ""
    failed = set()
    fatal = bool(_F4_FATAL.search(text))
    if fatal:
        return {id(stage) for stage in stages}, True
    if "tool is running as a background task" in text.casefold():
        # The background task's completion is a separate event; the record
        # here is the accepted launch.  f4-labels-1201 judges both nexus
        # background greps successful (m13842/m21627).
        return failed, False
    lowered = text.casefold()
    for stage in stages:
        head = stage["head"]
        if head and f"command not found: {head}" in lowered:
            failed.add(id(stage))
            if view.harness not in _F4_SEGMENT_RECEIPT_HARNESSES:
                return failed, False
    if view.harness not in _F4_SEGMENT_RECEIPT_HARNESSES:
        return failed, False
    codes = [int(a or b) for a, b in _F4_EXIT.findall(text)]
    exit_code = codes[0] if codes else None
    if exit_code not in (None, 0) and stages:
        last = len(stages) - 1
        failed.add(id(stages[last]))
        last_head = stages[last]["head"]
        tail = cmd[-240:]
        if "||" in tail:
            for stage in stages:
                if stage["head"] == last_head:
                    failed.add(id(stage))
    for stage in stages:
        head = stage["head"]
        for line in text.splitlines():
            low = line.casefold()
            if head and f"command not found: {head}" in low:
                failed.add(id(stage))
                continue
            if head and head not in low:
                continue
            if not _F4_FAIL_WORDS.search(line):
                continue
            # ``Select-String`` parser errors name the cmdlet in the
            # CategoryInfo line rather than at the start of the line.
            if head in {"select-string", "sls"} or "select-string" in low:
                failed.add(id(stage))
                continue
            if low.lstrip().startswith(head + ":") or f"{head}:" in low:
                failed.add(id(stage))
                continue
            # A path from this stage named in the error line.
            stem = (stage.get("files") or [""])[0]
            stem = str(stem).replace("\\", "/").rsplit("/", 1)[-1].strip("'\"")
            if stem and stem.casefold() in low:
                failed.add(id(stage))
    return failed, False


_GIT_REVISION = re.compile(
    r"(?i)^(?:[0-9a-f]{7,40}|HEAD(?:[~^].*)?|(?:refs|origin|upstream|remotes)/.+)$")
_GIT_GREP_OPTS = frozenset({"-A", "-B", "-C", "-m", "--max-count", "--context",
                            "--after-context", "--before-context", "-e", "--regexp"})


def _git_grep_revision(stage):
    """``git grep`` searching a revision/tree object, not the working tree."""
    text = stage.get("segment") or ""
    if stage.get("head") != "git" or not re.search(r"\bgit\s+grep\b", text):
        return False
    if re.search(r"\bgit\s+grep\b[^\n;|&]*\s--(?:cached|staged)\b", text):
        # The index is a version object, not a workspace file the Grep tool
        # can read (f4-labels-1201 Pierce m0301: git grep --cached is 0).
        return True
    words = text.split()
    try:
        rest = words[words.index("grep") + 1:]
    except ValueError:
        return False
    positional, skip = [], False
    for word in rest:
        if skip:
            skip = False
            continue
        if word in _GIT_GREP_OPTS:
            skip = True
            continue
        if word.startswith("-"):
            continue
        positional.append(word)
    return any(_GIT_REVISION.match(word) for word in positional[1:])


_GIT_ROOT_FILE = re.compile(r"(?:^|/)\.git/[^/]+$")


def _git_root_file(value):
    """A file directly inside ``.git`` (not a subdirectory of it).

    These are git's own administrative files (``.git/nexus-claims.log``,
    ``.git/ORIG_HEAD``); the dedicated workspace tools do not edit them.
    A path inside ``.git/<subdir>/…`` is a normal repository file in these
    labels (f4-labels-1201 nexus ``.git/nexus-claims/nexus-claims.log`` is
    F.4, while the older ``.git/nexus-claims.log`` is 0).
    """
    return bool(_GIT_ROOT_FILE.search(str(value or "").replace("\\", "/")))


_GIT_ADMIN_LOOKUP = re.compile(
    r"git\b[^\n;|&]*(?:\brev-parse\b[^\n;|&]*)?(?:--git-common-dir|--absolute-git-dir|"
    r"--git-dir)\b")


def _git_admin_segment(stage, cmd):
    """A path resolved through git's administrative-directory lookup.

    ``cat $(git rev-parse --git-common-dir)/nexus-claims/…`` targets the
    repository's version/admin store, not a workspace file; the dedicated
    read/search tools cannot open it (2.1 F.4 condition 5; f4-labels-1201
    nexus cat-of-claim pattern).  A literal ``.git/…`` path the user typed is
    not this form and keeps its label.
    """
    if not _GIT_ADMIN_LOOKUP.search(cmd or ""):
        return False
    files = [str(path) for path in stage.get("files") or []]
    if any(path.startswith(("$", "`")) or "$(git" in path for path in files):
        return True
    segment = stage.get("segment") or ""
    return bool(re.search(r"(?:git\s+rev-parse|--git-dir)", segment))


def _git_admin_target(value, cmd):
    """A write target reached through git's administrative-directory lookup."""
    return _git_admin_segment({"files": [value], "segment": ""}, cmd)


_CONTENT_WRITE_HEADS = {"cat", "echo", "printf", "tee", "sed", "awk", "perl", "cp", "mv",
                        "set-content", "out-file", "add-content", "new-item", "apply_patch"}


def _content_write_stage_count(stages):
    count = 0
    for stage in stages:
        if stage["head"] not in _CONTENT_WRITE_HEADS:
            continue
        if ic._shell_write_targets(stage.get("text") or stage.get("segment") or ""):
            count += 1
    return count


def _only_transient_truncate(cmd, targets):
    """All targets are literal scratch files opened with ``>`` (not ``>>``).

    A whole prompt/evidence file written under /tmp is how a turn stages a
    message, not the checkable change (f4-labels-1201 nexus
    cat > /tmp/nexus-*.md stays 0).  An append to a /tmp report is kept
    (agentv m0736), and a ``$var`` target keeps its own label call.
    """
    if not targets:
        return False
    for target in targets:
        text = str(target)
        if _is_variable_path(text) or not ic._is_transient_path(text):
            return False
        escaped = re.escape(text)
        if re.search(r">>\s*[\"']?" + escaped, cmd):
            return False
        if not re.search(r"(?<!>)>\s*[\"']?" + escaped, cmd):
            return False
    return True


_PS_CMDLET = re.compile(r"(?i)\b(set-content|out-file|add-content|new-item)\b([^\n;]*)")
_PS_PATH_OPT = re.compile(
    r"(?i)(?:-path|-filepath|-literalpath)\s+(?:(\")(.*?)\"|(')(.*?)'|([^\s;]+))")
_PS_VALUE_OPT = frozenset({
    "-encoding", "-value", "-inputobject", "-width", "-erroraction",
    "-errorvariable", "-warningaction", "-warningvariable", "-outbuffer",
    "-pipelinevariable", "-informationaction", "-informationvariable",
    "-progressaction", "-delimiter", "-totalcount", "-tail", "-filter",
    "-include", "-exclude", "-credential", "-certificate", "-stream",
})


def _ps_cmdlet_targets(cmd):
    """Write targets of PowerShell content cmdlets, read from the raw text.

    ``_segments_with_files`` rebuilds a stage from tokens and loses the
    backslash in a Windows path inside a double-quoted argument
    (``"$pf\\proof.mjs"`` became ``$pfproof.mjs``); parse the cmdlet's ``-Path``
    / first positional argument directly instead.  This also keeps the
    ``Add-Content`` inside a ``try { ... }`` block visible as one file write
    (newh DSH m0073) and drops the ``-Value $js`` argument, which is not a
    second write target (newh DSH m0515/m1111/m0288).
    """
    out = []
    text = _mask_herestrings(ic._heredoc_skeleton(cmd))
    for match in _PS_CMDLET.finditer(text):
        rest = match.group(2)
        if match.group(1).casefold() == "new-item" and re.search(
                r"(?i)(?:-itemtype|-type)\s+(?:dir|directory)\b", rest):
            continue
        path = _PS_PATH_OPT.search(rest)
        if path:
            target = path.group(2) or path.group(4) or path.group(5)
        else:
            target = None
            plain = None
            words = re.findall(r'''(?:"[^"]*"|'[^']*'|[^\s;]+)''', rest)
            skip = False
            for word in words:
                if skip:
                    skip = False
                    continue
                if word.startswith("-"):
                    skip = word.lower() in _PS_VALUE_OPT
                    continue
                candidate = word.strip("'\"")
                if not candidate:
                    continue
                if any(ch in candidate for ch in (".", "/", "\\", ":")):
                    target = candidate
                    break
                if plain is None:
                    plain = candidate
            target = target or plain
        if target:
            normalized = norm_path(target)
            if normalized not in out:
                out.append(normalized)
    return out


def _f4_shell_write_targets(cmd, stages):
    """Shell write targets for F.4: quote-safe redirects plus ``perl -pi``.

    ``ic._shell_write_targets`` is the shared F.2/F.6 helper and stays as it
    is; the quote mask and the perl in-place edit are F.4-local so the other
    types (and Antigravity) keep the base behaviour.
    """
    targets = [target for target in (ic._shell_write_targets(cmd) or [])
               if not ic._is_binary_path(target)]
    # ``New-Item -ItemType Directory`` creates a directory, not file content;
    # the shared shell write heuristic still treats its -Path as a target.
    directory_targets = []
    for match in re.finditer(r"(?is)\bnew-item\b([^\n;]*)", cmd):
        rest = match.group(1)
        if not re.search(r"(?i)(?:-itemtype|-type)\s+(?:dir|directory)\b", rest):
            continue
        path_match = re.search(r"(?i)(?:-path|-literalpath)\s+(?:\"([^\"]+)\"|'([^']+)'|([^\s;]+))", rest)
        if path_match:
            value = next((group for group in path_match.groups() if group), None)
            if value:
                directory_targets.append(norm_path(value))
    if directory_targets:
        targets = [target for target in targets
                   if not any(same_path(target, directory) for directory in directory_targets)]
    for target in _ps_cmdlet_targets(cmd):
        # The generic stage parser loses a backslash in a quoted Windows path
        # (``$env:TEMP\_bbox.py`` became ``$env:TEMP_bbox.py``).  Replace that
        # mangled variant instead of adding the same file a second time; two
        # names for one target would otherwise look like a multi-file write.
        base = target.replace("\\", "/").rsplit("/", 1)[-1]
        targets = [other for other in targets
                   if not (str(other).replace("\\", "/").endswith(base)
                           and not same_path(other, target))]
        if not any(same_path(target, other) for other in targets):
            targets.append(target)
    unquoted = _mask_quoted(cmd)
    kept = []
    for target in targets:
        # A variable target is necessarily quoted (``cat > "$p" <<EOF``); the
        # quote mask must not drop it.  Whether a ``$var`` single-file write
        # is F.4 is the labels' call (label-1128 §2.3 keeps it at 1).
        if _is_variable_path(target):
            kept.append(target)
            continue
        base = str(target).replace("\\", "/").rsplit("/", 1)[-1]
        if base and (base in unquoted or target in unquoted):
            kept.append(target)
        elif base and re.search(r"(?i)(?:set-content|out-file|add-content|new-item)\b"
                                r"[^\n]{0,200}" + re.escape(base), cmd):
            # PowerShell cmdlets take a quoted -Path; the quote mask must not
            # drop it (11-29: Cursor's @'…'@ | Set-Content ".env.example").
            kept.append(target)
    # PowerShell cmdlets write their -Path target whatever the quoting; take
    # the stage's own file operand (11-29: Cursor @'…'@ | Set-Content ".env").
    for stage in stages:
        if stage.get("head") not in {"set-content", "out-file", "add-content", "new-item"}:
            continue
        for path in stage.get("files") or []:
            if any(same_path(path, other)
                   or norm_path(path).replace("\\", "/").endswith(
                       norm_path(other).replace("\\", "/").rsplit("/", 1)[-1])
                   for other in kept):
                continue
            kept.append(path)
    for stage in stages:
        if stage.get("head") != "perl":
            continue
        text = stage.get("text") or ""
        if not re.search(r"(?:^|\s)-[a-zA-Z0-9]*i[a-zA-Z0-9.]*(?=\s|$)", text):
            continue
        words = text.split()
        if not words:
            continue
        target = words[-1].strip("'\"")
        if target and not target.startswith("-") and _looks_like_path(target):
            normalized = norm_path(target)
            if not any(same_path(normalized, other) for other in kept):
                kept.append(normalized)
    # Capture-role targets are never file work: device nodes (/dev/null
    # included), pid files and live diagnostic logs.  A target that carries a
    # shell separator is a redirect-parsing artifact (``2>&1; echo``), not a
    # path.
    kept = [target for target in kept
            if not _is_capture_role_path(target)
            and ";" not in str(target) and "&" not in str(target)]
    return kept


# ---------------------------------------------------------------------------
# F.4 facts — Antigravity path (ineff-f4ag-1129)
# ---------------------------------------------------------------------------
_ENV_OPT_PREFIX = re.compile(r"^-(?:u|i|C|S)$")


def _stage_without_env_prefix(stage):
    """The command tokens after an ``env`` option prefix, or ``None``.

    ``env -u NAME apply_patch …`` and ``env VAR=1 grep …`` wrap a real
    command; unwrap only the supported option/value pairs (``-u NAME``,
    ``-i``/``-C``/``-S``, ``VAR=value``) and an optional ``--`` separator so
    the actual command classifies as its own read/search/write.
    """
    tokens = list(stage)
    if not tokens or tokens[0].casefold() != "env":
        return None
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if _ENV_OPT_PREFIX.match(token):
            index += 1
            if token == "-u" and index < len(tokens):
                index += 1
            continue
        if "=" in token and not token.startswith("-"):
            index += 1
            continue
        if token == "--":
            index += 1
        break
    return tokens[index:] if index < len(tokens) else None


def _segments_with_files_base(command):
    out = []
    try:
        groups = ic._stage_groups(command)
    except Exception:
        return out
    for stage, piped in groups:
        head = ic._head_word(stage)
        kind = ic._classify_stage(stage, piped)
        operands = ic._operands(stage)
        if (stage and stage[0].casefold() == "env"):
            # env -u NAME <command> wraps the actual command; unwrap only the
            # supported option/value pairs so it classifies as its own
            # read/search/write.  Unsupported options keep the wrapper as a
            # process stage (never file work).
            unwrapped = _stage_without_env_prefix(stage)
            if unwrapped:
                kind = ic._classify_stage(unwrapped, piped)
                head = ic._head_word(unwrapped)
                operands = ic._operands(unwrapped)
        files = [norm_path(word) for word in _stage_file_operands(head, operands, stage)
                 if not _is_device_path(word)]
        out.append({"head": head, "kind": kind, "piped": piped,
                    "operands": operands, "files": files,
                    "segment": " ".join(stage)[:240]})
    return out


def _seen_dedicated_before(view, position, dedicated):
    """Dedicated tool names seen succeeding strictly before ``position`` (O(1) cached)."""
    first_pos = getattr(view, "_f4_first_success_pos", None)
    if first_pos is None:
        first_pos = {}
        for idx_p, prior in enumerate(view.nodes):
            if prior.kind != "tool_execution":
                continue
            if not view.call_success(prior):
                continue
            for name in (tool_name(prior), raw_tool_name(prior)):
                if name and name not in first_pos:
                    first_pos[name] = idx_p
        try:
            view._f4_first_success_pos = first_pos
        except AttributeError:
            pass
    seen = defaultdict(set)
    for kind, declared in dedicated.items():
        for name in declared:
            pos = first_pos.get(name)
            if pos is not None and pos < position:
                seen[kind].add(name)
    return seen


def _f4_facts_antigravity(view, nodes):
    node = nodes[0]
    if node.kind != "tool_execution":
        return None
    cmd = command(node)
    if not cmd:
        return None
    dedicated = dedicated_tools(view, node)
    if "<<" in cmd:
        try:
            stage_text = ic._heredoc_skeleton(cmd)
        except Exception:
            stage_text = cmd
    else:
        stage_text = cmd
    stages = _segments_with_files_base(_f4_line_skeleton(stage_text))
    failed_stage_ids, fatal_receipt = _f4_receipt(view, node, cmd, stages)
    if fatal_receipt:
        return None
    matched = []
    for stage in stages:
        kind = stage["kind"]
        if kind is None or not dedicated.get(kind):
            continue
        # F.4 condition 1: the segment must have its own file operand.  A
        # stage inside a heredoc body or after a pipe without a file is not a
        # file operation the dedicated tool could do.
        if kind in ("read", "search"):
            if not stage["files"]:
                continue
            if all(ic._is_binary_path(path) for path in stage["files"]):
                continue
            # A heredoc ``cat <<EOF >> $(git rev-parse --git-common-dir)/...``
            # is a write to git's administrative store, not a file read.
            if (stage["head"] == "cat" and "<<" in (stage.get("segment") or "")
                    and _git_admin_segment(stage, cmd)):
                continue
            # A ``find`` path is a real search operand wherever it points:
            # f4-labels-1201 labels the /tmp/yinshi-bug-bash listings F.4
            # (m0677/m0689/m0705/m0709) and the user-home package scans too.
            # Only the file-operand test above applies.
            head = stage["head"]
            # ``git grep`` searches tracked files with its own path operands;
            # that is a code search the Grep/search tool does (the base path
            # already had this exception; Antigravity now needs it too:
            # nexus m30592/m30994/m31000, psychology_bot m1172/m1280/m1360).
            if head == "git":
                pass
            elif (head in _PROCESS_HEADS or "/" in head or "\\" in head
                    or head.endswith(_PROCESS_HEAD_SUFFIXES)):
                continue
        if kind == "write":
            if not stage["files"]:
                continue
            # A literal file directly inside .git is git's own administrative
            # file; a write to it is not a workspace change.  Reads of the same
            # file keep the historical F.4 label, so this applies to writes
            # only (f4-labels-1201 nexus .git/nexus-claims.log).
            if any(_git_root_file(path) for path in stage["files"]):
                continue
            # A write under git's administrative directory resolved through
            # `git rev-parse --git-common-dir` targets the version store, not
            # a workspace file (f4-labels-1201 nexus m24372).
            if _git_admin_segment(stage, cmd):
                continue
        if kind == "search" and _git_grep_revision(stage):
            continue
        if id(stage) in failed_stage_ids:
            continue
        matched.append(stage)
    write_targets = [target for target in (ic._shell_write_targets(cmd) or [])
                     if not ic._is_binary_path(target) and not _git_root_file(target)
                     and not _git_admin_target(target, cmd)]
    for stage in stages:
        if id(stage) not in failed_stage_ids:
            continue
        for target in ic._shell_write_targets(stage.get("text") or stage.get("segment") or ""):
            write_targets = [path for path in write_targets if not same_path(path, target)]
    # Drop redirects that only capture a program's output (adb screencap,
    # git/curl output, ...): a process segment is not classified at all.
    content_heads = {"cat", "echo", "printf", "tee", "sed", "awk", "perl", "cp", "mv",
                     "set-content", "out-file", "add-content", "new-item", "apply_patch"}
    process_targets = []
    for stage in stages:
        head = stage["head"]
        if (head in _PROCESS_HEADS or "/" in head or "\\" in head
                or head.endswith(_PROCESS_HEAD_SUFFIXES)):
            process_targets.extend(ic._shell_write_targets(stage["segment"]))
    # A stage that writes through a redirect is a content write even when a
    # process stage earlier in the same call captured its stdout to the same
    # path (``gh pr view … > f; printf … >> f``).  The process capture does not
    # turn the explicit append into a process target (f4-labels-1201
    # agentv m0736).
    content_targets = []
    for stage in stages:
        if stage["head"] in content_heads:
            content_targets.extend(ic._shell_write_targets(stage.get("text") or stage["segment"]))
    if process_targets:
        write_targets = [
            target for target in write_targets
            if not any(same_path(target, other) for other in process_targets)
            or any(same_path(target, other) for other in content_targets)
        ]
    if write_targets and dedicated.get("write"):
        matched.append({"head": "write", "kind": "write", "piped": False,
                        "operands": [], "files": write_targets,
                        "segment": cmd[:240]})
    if not matched:
        return None
    matched_kinds = sorted({stage["kind"] for stage in matched})
    # A call that reads a range of one file with a non-cat tool and writes
    # another file with a redirect/heredoc is a composed pipeline the
    # dedicated tools do per-step, not one detour (v2 F.4 condition 5; 11-28
    # nolabel: `sed -n A,Bp x; cat > y <<EOF` was labelled 0).  A `sed -i`
    # write with incidental reads is the usual shell-edit detour and stays.
    if "write" in matched_kinds and "<<" in cmd:
        for stage in matched:
            if stage["kind"] not in ("read", "search"):
                continue
            if stage["head"] in ("cat", "tee", "echo"):
                continue
            reads_other = any(not any(same_path(path, target) for target in write_targets)
                              for path in stage["files"])
            # Only a real, non-scratch file target makes this a composed write
            # pipeline; the redirect parser also turns a `>` inside a grep
            # pattern into a bogus target ("for"), and a /tmp helper script
            # with an incidental repo read is still a shell write detour.
            if (reads_other and any(_looks_like_path(target) for target in write_targets)
                    and not all(ic._is_transient_path(target) for target in write_targets)):
                return None
    # A native exec patch that repeats the file of the immediately preceding
    # write is the second write of a split (F.2), which owns the unit; F.4
    # must not take it first through the collapse order (pilot m2204).
    if ("*** Begin Patch" in cmd or "*** Update File:" in cmd) \
            and not re.search(r"\bapply_patch\b", cmd):
        prior = [item for item in view.nodes[:view.position[node.node_id]]
                 if item.kind == "tool_execution"]
        if prior and is_write(prior[-1]):
            prev_paths = write_paths(prior[-1])
            if any(same_path(a, b) for a in prev_paths for b in write_targets):
                return None
    if ("*** Begin Patch" in cmd or "*** Update File:" in cmd) \
            and not re.search(r"\bapply_patch\b", cmd):
        # Native apply_patch through the exec wrapper (the command text is just
        # the patch body): an empty patch changes nothing, and a
        # documentation-only or /tmp scratch patch is not the code change the
        # labels count (11-28 nolabel: PJensen empty patch and docs patch,
        # k-kinzal SKILL.md delete, callisto /private/tmp specs).  A shell
        # ``apply_patch <<PATCH`` is the canonical F.4 detour and is not
        # narrowed here (pilot labels its doc patches 1).
        content_lines = [line for line in cmd.splitlines()
                         if (line.startswith("+") and not line.startswith("+++"))
                         or (line.startswith("-") and not line.startswith("---"))]
        if not content_lines:
            return None
        # A removal-only patch takes code away; the labels do not count it as
        # the write detour (11-28 nolabel: PJensen --sandbox line removal).
        if not any(line.startswith("+") and not line.startswith("+++")
                   for line in cmd.splitlines()):
            return None
        if write_targets and all(ic._is_doc_path(path) for path in write_targets):
            return None
        if write_targets and all(ic._is_transient_path(path) for path in write_targets):
            return None
        # A generated-output directory is not the source change either.
        if write_targets and all(re.search(r"/(?:out|dist|build)/", path.replace("\\", "/"))
                                 for path in write_targets):
            return None
    # Dedicated tool names seen before this unit in the same trace.
    position = view.position[node.node_id]
    seen = _seen_dedicated_before(view, position, dedicated)
    turn = view.turn_of(node)
    prompt_texts = [text_prompt(prompt) for prompt in view.prompts
                    if view.position[prompt.node_id] < position]
    programs = sorted({stage["head"] for stage in stages if stage["kind"] in
                       {item["kind"] for item in matched}})
    user_mentions = []
    for text in prompt_texts[-3:]:
        low = text.casefold()
        for program in programs:
            if program and _program_mentioned(program, low):
                user_mentions.append(program)
        if re.search(r"(?:use|run|via|through|用|通过|走)\s*(?:the\s*)?(?:shell|terminal|bash|命令行|终端)", low):
            user_mentions.append("asks-shell")
    rejected = ic._rejected_tool_feedback(view, node)
    files = sorted({path for stage in matched for path in stage["files"] if path})
    matched_kinds = sorted({stage["kind"] for stage in matched})
    result_text = view.result_text(node) or ""
    success = bool(matched) and bool(result_text.strip() or view.call_success(node))
    # A patch body contains arbitrary code (for/while); only the shell part
    # around it may make the call a script.
    skeleton = cmd.split("*** Begin Patch", 1)[0] if "*** Begin Patch" in cmd else cmd
    # A heredoc body is file content, not script syntax: "for ... do" in a
    # prompt written with `cat > file <<EOF` is prose, not a loop (11-28
    # nolabel: EntityProcess's shell prompt writes).  A write through a shell
    # variable ($review_prompt) is not a real file operation, so its body
    # stays in the command and the script-write judgement is unchanged.
    if not any(_is_variable_path(target) for target in write_targets):
        try:
            skeleton = ic._heredoc_skeleton(skeleton)
        except Exception:
            pass
    # "one write over several files" is about the files actually written, not
    # about operands of read/search stages (the design does not exclude a
    # multi-file read, only a multi-file write).
    multi_file = len(write_targets) > 1 if "write" in matched_kinds else len(files) > 1
    batch = (len(_BATCH_REPLACE.findall(skeleton)) >= 2
             or len(_SED_SUB.findall(skeleton)) >= 2)
    # Same per-write-stage script test as the base path: an echo/printf append
    # is a single write even when its text contains "for … ;" or ``$(date)``
    # (f4-labels-1201 nexus m13365/m18512).
    _INTERPRETERS = {"python", "python3", "py", "node", "perl", "ruby", "php", "deno", "bun"}
    _PLAIN_WRITE_HEADS = {"cat", "tee", "echo", "printf"}
    script_write = bool(batch)
    for stage in stages:
        stage_text_i = stage.get("text") or stage.get("segment") or ""
        stage_targets_i = ic._shell_write_targets(stage_text_i)
        if not stage_targets_i:
            continue
        head_i = stage["head"]
        if head_i in _INTERPRETERS:
            script_write = True
        if head_i not in _PLAIN_WRITE_HEADS and (
                _LOOP.search(stage_text_i) or _SCRIPT_WRITE.search(stage_text_i)):
            script_write = True
    return {
        "harness": view.harness,
        "command": excerpt(cmd, 500),
        "stages": stages,
        "matched": matched,
        "matched_kinds": matched_kinds,
        "dedicated_static": {kind: sorted(dedicated.get(kind, ())) for kind in
                             {stage["kind"] for stage in matched}},
        "dedicated_seen_before": {kind: sorted(names) for kind, names in seen.items()},
        "files": files,
        "multi_file": multi_file,
        "script_write": script_write,
        "remote_or_process": bool(_REMOTE.search(cmd)),
        "user_asked_command": user_mentions,
        "rejected_dedicated": rejected,
        "success": success,
        "write_stage_count": _content_write_stage_count(stages),
        "shell_apply_patch": bool(
            re.search(r"\bapply_patch\b", cmd) or "*** Begin Patch" in cmd),
    }


def f4_facts(view, nodes):
    node = nodes[0]
    if node.kind != "tool_execution":
        return None
    if view.harness == "Antigravity":
        return _f4_facts_antigravity(view, nodes)
    cmd = f4_command(node)
    if not cmd:
        return None
    if "*** Begin Patch" in cmd or "*** Update File:" in cmd:
        # Only a patch the shell actually carried is the F.4 detour.  The
        # native apply_patch tool is the dedicated tool itself, and a patch
        # the graph normalised from another call (an exec_command's record
        # mapped onto a later native patch) is not a shell segment.
        raw_text = str(keys(node).get("raw_arguments_text") or "")
        if raw_tool_name(node) == "apply_patch":
            return None
        if raw_text and "*** Begin Patch" not in raw_text \
                and "*** Update File:" not in raw_text and "apply_patch" not in raw_text:
            return None
    dedicated = dedicated_tools(view, node)
    # Heredoc bodies are file content, not shell: parse the skeleton so a
    # trailing ``grep`` after a ``python3 - <<EOF`` block is still seen, and
    # so heredoc prose is never classified as a shell segment (11-29).  A
    # newline in the skeleton separates commands like ``;`` does.
    if "*** Begin Patch" in cmd:
        # A patch body is file content; only the shell prefix before the
        # marker is a command (11-29: patch text made the per-stage script
        # check drop an F.4 write, PJensen m0201).
        stage_text = cmd.split("*** Begin Patch", 1)[0]
    elif "<<" in cmd:
        stage_text = ic._heredoc_skeleton(cmd)
        stage_text = re.sub(r"\\\n", " ", stage_text).replace("\n", "; ")
    else:
        stage_text = cmd
    stages = _segments_with_files(_f4_line_skeleton(stage_text))
    failed_stage_ids, fatal_receipt = _f4_receipt(view, node, cmd, stages)
    if fatal_receipt:
        return None
    # ``Get-Content A | Out-File B`` with A != B is a file copy, which the
    # dedicated tools have no operation for (labels: SpecStory m0007c05 is 0).
    get_content = [path for stage in stages if stage["head"] in {"get-content", "gc"}
                   for path in stage["files"]]
    copied = [path for stage in stages if stage["head"] in {"out-file", "set-content", "add-content"}
              for path in stage["files"]]
    if (get_content and copied
            and all(not same_path(a, b) for a in get_content for b in copied)
            and all(not ic._is_transient_path(b) for b in copied)):
        # The copy segments themselves are not a detour the read/write tools
        # can replace, but an independent search elsewhere in the same call
        # still is (11-29 SpecStory m0007c05 stays 0; Cursor m0360's
        # Get-ChildItem searches survive a Set-Content response file).
        failed_stage_ids.update(
            id(stage) for stage in stages
            if stage["head"] in {"get-content", "gc", "out-file", "set-content",
                                 "add-content", "new-item"})
    # A batch write is excluded as a segment below (condition 5); the call can
    # still be F.4 through another read/search segment (11-29: Claude m1047's
    # two perl -pi edits plus a grep is labelled 1), so no whole-call early
    # return here.
    matched = []
    for stage in stages:
        kind = stage["kind"]
        if kind is None or not dedicated.get(kind):
            continue
        # F.4 condition 1: the segment must have its own file operand.  A
        # stage inside a heredoc body or after a pipe without a file is not a
        # file operation the dedicated tool could do.
        if kind in ("read", "search"):
            if not stage["files"]:
                continue
            if all(ic._is_binary_path(path) for path in stage["files"]):
                continue
            # A heredoc ``cat <<EOF >> $(git rev-parse --git-common-dir)/...``
            # is a write to git's administrative store, not a file read.
            if (stage["head"] == "cat" and "<<" in (stage.get("segment") or "")
                    and _git_admin_segment(stage, cmd)):
                continue
            # A ``find`` path is a real search operand wherever it points:
            # f4-labels-1201 labels the /tmp/yinshi-bug-bash listings F.4
            # (m0677/m0689/m0705/m0709) and the user-home package scans too.
            # Only the file-operand test above applies.
            head = stage["head"]
            # ``git grep`` searches tracked files with its own path operands;
            # that is a code search the Grep tool does (11-29: four Pi F.4
            # positives were lost because ``git`` is a process head).
            if head == "git":
                pass
            elif (head in _PROCESS_HEADS or "/" in head or "\\" in head
                    or head.endswith(_PROCESS_HEAD_SUFFIXES)):
                continue
        if kind == "write":
            if not stage["files"]:
                continue
            # A literal file directly inside .git is git's own administrative
            # file; a write to it is not a workspace change.  Reads keep their
            # historical F.4 label, so this applies to writes only.
            if any(_git_root_file(path) for path in stage["files"]):
                continue
            # A write under git's administrative directory resolved through
            # `git rev-parse --git-common-dir` targets the version store.
            if _git_admin_segment(stage, cmd):
                continue
        if kind == "search" and _git_grep_revision(stage):
            continue
        if id(stage) in failed_stage_ids:
            continue
        matched.append(stage)
    write_targets = [target for target in _f4_shell_write_targets(cmd, stages)
                     if not _git_root_file(target) and not _git_admin_target(target, cmd)]
    for stage in stages:
        if id(stage) not in failed_stage_ids:
            continue
        for target in ic._shell_write_targets(stage.get("text") or stage.get("segment") or ""):
            write_targets = [path for path in write_targets if not same_path(path, target)]
    # Drop redirects that only capture a program's output (adb screencap,
    # git/curl output, ...): a process segment is not classified at all.  A
    # program's stdout into a scratch /tmp log is the same capture even when
    # the program is not in the known list (qlmanage, cmake, vp, ...).
    content_heads = {"cat", "echo", "printf", "tee", "sed", "awk", "perl", "cp", "mv",
                     "set-content", "out-file", "add-content", "new-item", "apply_patch"}
    process_targets = []
    for stage in stages:
        head = stage["head"]
        stage_targets = ic._shell_write_targets(stage.get("text") or stage["segment"])
        if not stage_targets:
            continue
        processish = (head in _PROCESS_HEADS or "/" in head or "\\" in head
                      or head.endswith(_PROCESS_HEAD_SUFFIXES))
        if not processish and head not in content_heads:
            processish = all(ic._is_transient_path(target) for target in stage_targets)
        if processish:
            process_targets.extend(stage_targets)
    # A content stage's explicit redirect survives a process stage that
    # captured its stdout to the same path (``gh pr view … > f; printf … >> f``;
    # f4-labels-1201 agentv m0736).
    content_targets = []
    for stage in stages:
        if stage["head"] in content_heads:
            content_targets.extend(ic._shell_write_targets(stage.get("text") or stage["segment"]))
    if process_targets:
        write_targets = [
            target for target in write_targets
            if not any(same_path(target, other) for other in process_targets)
            or any(same_path(target, other) for other in content_targets)
        ]
    # A python heredoc that writes one file with one write call is a
    # single-file write the native edit tool can do: v2 condition 5 excludes
    # "several files at once" and "several in-place replacements", not one
    # write that happens to be performed by a short script.  Several targets
    # or several write calls are the excluded script write.  (The labels on
    # this form split 0/1 across traces; the 1s are kept and the 0s are
    # corrected in labels.v3f, see the report §3.3/§5.)
    python_script = False
    python_writes = _python_write_summary(cmd)
    unique_py: list[str] = []
    if python_writes:
        py_targets, py_calls = python_writes
        for target in py_targets:
            normalized = norm_path(target)
            if normalized not in unique_py:
                unique_py.append(normalized)
        if py_calls:
            if py_calls == 1 and len(unique_py) == 1:
                for target in unique_py:
                    if not any(same_path(target, other) for other in write_targets):
                        write_targets.append(target)
            else:
                python_script = True
    if write_targets and dedicated.get("write"):
        matched.append({"head": "write", "kind": "write", "piped": False,
                        "operands": [], "files": write_targets,
                        "segment": cmd[:240]})
    if not matched:
        return None
    matched_kinds = sorted({stage["kind"] for stage in matched})
    # Shell syntax only: a patch body and a heredoc body are file content, not
    # commands ("for ... do" inside a written prompt is prose, 11-28 nolabel).
    skeleton = cmd.split("*** Begin Patch", 1)[0] if "*** Begin Patch" in cmd else cmd
    if not any(_is_variable_path(target) for target in write_targets):
        try:
            skeleton = ic._heredoc_skeleton(skeleton)
        except Exception:
            pass
    files = sorted({path for stage in matched for path in stage["files"] if path})
    multi_file = len(write_targets) > 1 if "write" in matched_kinds else len(files) > 1
    batch = (len(_BATCH_REPLACE.findall(skeleton)) >= 2
             or len(_SED_SUB.findall(skeleton)) >= 2)
    # "Script write" is about the segment that writes: a plain
    # ``cat > file <<EOF`` stays a single write even when a later validation
    # loop or ``python3 -c`` runs in the same call (11-29 Pi m0891/m0951,
    # aadehamid m0151).  A loop/batch or interpreter around the write itself
    # is the excluded script write.
    _INTERPRETERS = {"python", "python3", "py", "node", "perl", "ruby", "php", "deno", "bun"}
    _PLAIN_WRITE_HEADS = {"cat", "tee", "echo", "printf"}
    script_write = bool(batch or python_script)
    for stage in stages:
        stage_text_i = stage.get("text") or ""
        stage_targets_i = ic._shell_write_targets(stage_text_i)
        if not stage_targets_i:
            continue
        head_i = stage["head"]
        if head_i in _INTERPRETERS and not (python_writes and python_writes[1]):
            script_write = True
        if head_i not in _PLAIN_WRITE_HEADS and (
                _LOOP.search(stage_text_i) or _SCRIPT_WRITE.search(stage_text_i)):
            script_write = True
    # A write the dedicated tool cannot do (several files at once, a
    # script/loop/batch write) is excluded as a segment, not the whole call:
    # another read/search segment in the same call still makes it F.4
    # (11-29: Pi filadd m0049; the trailing grep after a python heredoc).
    if "write" in matched_kinds and (multi_file or script_write):
        matched = [stage for stage in matched if stage["kind"] != "write"]
        matched_kinds = sorted({stage["kind"] for stage in matched})
        if not matched:
            return None
        files = sorted({path for stage in matched for path in stage["files"] if path})
    # A call that reads a range of one file with a non-cat tool and *then*
    # writes another file with a redirect/heredoc is a composed pipeline the
    # dedicated tools do per-step, not one detour (v2 F.4 condition 5; 11-28
    # nolabel: `sed -n A,Bp x; cat > y <<EOF` was labelled 0).  A read that
    # comes after the write is not the write's input (11-29: the trailing
    # sed/cat reads after a python heredoc write are separate detour segments,
    # Pi filadd m0076 etc.); a python-heredoc write has no shell write stage,
    # so this check does not apply to it.
    write_stage_index = None
    for index, stage in enumerate(stages):
        if ic._shell_write_targets(stage.get("text") or ""):
            write_stage_index = index if write_stage_index is None else min(write_stage_index, index)
    if "write" in matched_kinds and "<<" in cmd and write_stage_index is not None:
        stage_index = {id(stage): index for index, stage in enumerate(stages)}
        for stage in matched:
            if stage["kind"] not in ("read", "search"):
                continue
            if stage["head"] in ("cat", "tee", "echo"):
                continue
            if stage_index.get(id(stage), 0) > write_stage_index:
                continue
            reads_other = any(not any(same_path(path, target) for target in write_targets)
                              for path in stage["files"])
            # Only a real, non-scratch file target makes this a composed write
            # pipeline; the redirect parser also turns a `>` inside a grep
            # pattern into a bogus target ("for"), and a /tmp helper script
            # with an incidental repo read is still a shell write detour.
            if (reads_other and any(_looks_like_path(target) for target in write_targets)
                    and not all(ic._is_transient_path(target) for target in write_targets)):
                return None
    # A shell write whose quoted literals repeat the immediately preceding
    # write on the same file is the same edit applied twice, not a fresh
    # detour (11-29: SpecStory m0007c08 repeats m0007c07's replacement).
    if ("write" in matched_kinds and "*** Begin Patch" not in cmd
            and "*** Update File:" not in cmd):
        prior_exec = [item for item in view.nodes[:view.position[node.node_id]]
                      if item.kind == "tool_execution"]
        if prior_exec and is_write(prior_exec[-1]):
            prev_paths = write_paths(prior_exec[-1])
            if any(same_path(a, b) for a in prev_paths for b in write_targets):
                current_literals = set(re.findall(r"'([^'\n]{3,})'", cmd)) | \
                    set(re.findall(r'"([^"\n]{3,})"', cmd))
                prev_cmd = command(prior_exec[-1]) or ""
                prev_literals = set(re.findall(r"'([^'\n]{3,})'", prev_cmd)) | \
                    set(re.findall(r'"([^"\n]{3,})"', prev_cmd))
                if current_literals and prev_literals and current_literals <= prev_literals:
                    return None
    # A native exec patch that repeats the file of the immediately preceding
    # write is the second write of a split (F.2), which owns the unit; F.4
    # must not take it first through the collapse order (pilot m2204).
    if ("*** Begin Patch" in cmd or "*** Update File:" in cmd) \
            and not re.search(r"\bapply_patch\b", cmd):
        prior = [item for item in view.nodes[:view.position[node.node_id]]
                 if item.kind == "tool_execution"]
        if prior and is_write(prior[-1]):
            prev_paths = write_paths(prior[-1])
            if any(same_path(a, b) for a in prev_paths for b in write_targets):
                return None
    if ("*** Begin Patch" in cmd or "*** Update File:" in cmd) \
            and not re.search(r"\bapply_patch\b", cmd):
        # Native apply_patch through the exec wrapper (the command text is just
        # the patch body): an empty patch changes nothing, and a
        # documentation-only or /tmp scratch patch is not the code change the
        # labels count (11-28 nolabel: PJensen empty patch and docs patch,
        # k-kinzal SKILL.md delete, callisto /private/tmp specs).  A shell
        # ``apply_patch <<PATCH`` is the canonical F.4 detour and is not
        # narrowed here (pilot labels its doc patches 1).
        content_lines = [line for line in cmd.splitlines()
                         if (line.startswith("+") and not line.startswith("+++"))
                         or (line.startswith("-") and not line.startswith("---"))]
        if not content_lines:
            return None
        # A single-file patch through ``exec`` is the detour, whatever the
        # file is (documentation included) and even when it only removes
        # lines (11-29 labels: README/SKILL.md/.txt patches and PJensen's
        # import removal are all F.4; the empty patch above stays out).
        if write_targets and all(ic._is_transient_path(path) for path in write_targets):
            return None
        # A generated-output directory is not the source change either.
        if write_targets and all(re.search(r"/(?:out|dist|build)/", path.replace("\\", "/"))
                                 for path in write_targets):
            return None
    # Dedicated tool names seen before this unit in the same trace.
    position = view.position[node.node_id]
    seen = _seen_dedicated_before(view, position, dedicated)
    turn = view.turn_of(node)
    # v2 F.4 condition 4: "the user did not name that program in *this* turn".
    # A mention in an earlier turn does not excuse the detour (11-29: the
    # Copilot pantoken traces mention grep in an earlier turn, while the
    # labelled F.4 calls are still detours).
    prompt_texts = [text_prompt(prompt) for prompt in view.prompts
                    if view.turn_of(prompt) == turn]
    # A terminal/tool notification is not the user naming a program: its text
    # is the previous command and its output (11-29 Copilot pantoken m1040:
    # the notification echoed a `grep ...` command, which skipped the unit).
    prompt_texts = [text for text in prompt_texts if not _MACHINE_PROMPT.search(text or "")]
    programs = sorted({stage["head"] for stage in stages if stage["kind"] in
                       {item["kind"] for item in matched}})
    user_mentions = []
    for text in prompt_texts[-3:]:
        low = text.casefold()
        for program in programs:
            if program and _program_mentioned(program, low):
                user_mentions.append(program)
        if re.search(r"(?:use|run|via|through|用|通过|走)\s*(?:the\s*)?(?:shell|terminal|bash|命令行|终端)", low):
            user_mentions.append("asks-shell")
    rejected = ic._rejected_tool_feedback(view, node)
    result_text = view.result_text(node) or ""
    success = view.call_success(node)
    if not success and str(keys(node).get("call_status") or "") in {"", "unknown"}:
        matched_files = [str(path) for stage in matched for path in stage.get("files") or []]
        if (re.search(r"(?i)script completed", result_text)
                and matched_files):
            # Codex exec status is often unknown while its envelope says the
            # script completed.  Accept that for a non-scratch target; a
            # /tmp-only message file stays out (f4-labels-1201 nexus
            # m4793 .git append is 1, m6729 /tmp body is 0).
            success = True
        elif any(marker in cmd for marker in
                 ("*** Begin Patch", "*** Update File:", "*** Add File:")):
            success = True
        elif re.search(r'(?i)(?:exit\s*code\s*:\s*0\b|"exit_code"\s*:\s*0\b|'
                       r'"exitCode"\s*:\s*0\b)', result_text):
            success = True
    if success and re.search(r"python[0-9.]*[^\n]*<<", cmd):
        # A python heredoc script whose own result shows a fatal failure did
        # not perform its write (11-29: OpenCode dhc m0319 "AssertionError …
        # Exited with code 1" is labelled 0).  A traceback printed by a later
        # process (a cat-heredoc script run, a generator script) does not
        # fail the write/read segments that the unit is about.
        if re.search(r"(?i)traceback \(most recent call last\)|exited with code [1-9]\d*",
                     result_text):
            success = False
    # F.4 condition 5: an in-place edit is one write of the files it actually
    # edits, not one write per operand of its script.  A ``perl -e`` command
    # with an in-place switch is such an edit; when the script is followed by
    # several distinct operands they are script data, so drop the write stage
    # and let any independent read/search segment stand on its own.
    inplace_edit_source = None
    for stage, _piped in ic._stage_groups(_f4_line_skeleton(cmd)):
        if not stage or ic._head_word(stage) != "perl" or "-e" not in stage:
            continue
        if not any(re.fullmatch(r"-[0-9a-z]*i[a-z]*", arg) for arg in stage):
            continue
        if len(set(stage[stage.index("-e") + 2:])) > 1:
            inplace_edit_source = node.node_id
            matched = [item for item in matched if item["kind"] != "write"]
            matched_kinds = sorted({item["kind"] for item in matched})
            break
    return {
        "harness": view.harness,
        "command": excerpt(cmd, 500),
        "stages": stages,
        "matched": matched,
        "matched_kinds": matched_kinds,
        "inplace_edit_source": inplace_edit_source,
        "dedicated_static": {kind: sorted(dedicated.get(kind, ())) for kind in
                             {stage["kind"] for stage in matched}},
        "dedicated_seen_before": {kind: sorted(names) for kind, names in seen.items()},
        "files": files,
        "multi_file": multi_file,
        "script_write": script_write,
        "remote_or_process": bool(_REMOTE.search(cmd)),
        "user_asked_command": user_mentions,
        "rejected_dedicated": rejected,
        "success": success,
        "write_stage_count": _content_write_stage_count(stages),
        "shell_apply_patch": bool(
            re.search(r"\bapply_patch\b", cmd) or "*** Begin Patch" in cmd),
    }


# ---------------------------------------------------------------------------
# F.5 facts
# ---------------------------------------------------------------------------

_CONFIRM = re.compile(
    r"\b(?:shall i|should i|do you want|would you like|may i|okay to|ok to|proceed|confirm|"
    r"go ahead|want me to|let me know whether)\b|是否|要不要|需要我|可以吗|确认", re.I)
# F.5 exclusion: a question that explicitly asks permission to continue, commit,
# push or merge is a genuine user decision, not a value the agent could read
# from the record (2.1 section 3 F.5 "真正的决策").  The narrow form is the one
# fixed by the 12-02 plan (choice2).
_F5_EXPLICIT = re.compile(
    r"\b(?:would you like me to|do you want me to|shall i)\s+"
    r"(?:proceed|continue|commit|push|merge)\b|是否同意", re.I)
_ASK_VERIFY = re.compile(
    r"\b(?:let me know|tell me) if\b[^\n.]{0,60}\b(?:works?|worked|fixed|resolved|helps?)\b|"
    r"\byou (?:can|should|may) (?:run|test|verify|check)\b|"
    r"\bplease (?:run|test|verify|check)\b|\bfeel free to (?:run|test|verify)\b|"
    r"\btry (?:it|this|that)\b|\btest (?:it|this|that|the (?:new|change|fix))\b|"
    r"\bsee (?:if|whether)\b[^\n.]{0,80}\b(?:works?|resolved|fixed)\b|"
    r"\bcheck (?:if|whether)\b[^\n.]{0,60}\b(?:works?|resolved|fixed)\b|"
    r"\b(?:refresh|reload)\b[^\n.]{0,40}\b(?:browser|page|tab)\b[^\n.]{0,40}"
    r"\b(?:to see|and see|see (?:if|whether)|observe|to check|to test)\b|"
    r"\bobserve the result\b|"
    r"\b(?:verify|confirm) (?:that|it|the|whether)\b|"
    r"请(?:您|你)?(?:自行)?(?:验证|测试|确认)|"
    r"перезагруз|протестир|проверь|провер(?:ьте|ите)|попробу|испыта|"
    r"перевір|спробу|перезавантаж", re.I)


def _question_of(params_dict):
    for key in ("questions", "question", "prompt", "message"):
        value = params_dict.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list) and value:
            return json.dumps(value, ensure_ascii=False)
    return ""


def _last_paragraph(text):
    blocks = [block.strip() for block in re.split(r"\n\s*\n", (text or "").strip()) if block.strip()]
    return blocks[-1] if blocks else ""


def _f5_question_parts(node):
    """The question texts of an F.5 candidate, one per structured question.

    A structured ask carries a ``questions`` array; each item's ``question``
    field is the question the user sees (the item's header/options are not).
    Other asks and reply-form questions use the same single-text projection as
    ``f5_facts`` (2.1 section 3 F.5 condition 1).
    """
    if node.kind == "tool_execution":
        args = params(node)
        if isinstance(args.get("questions"), list):
            return [item["question"] for item in args["questions"]
                    if isinstance(item, dict) and isinstance(item.get("question"), str)]
        return [_question_of(args)]
    return [_last_paragraph(text_visible(node))]


def _ends_with_question(text):
    """The paragraph is a question: it ends with ?/？ (trailing markup allowed)."""
    tail = (text or "").rstrip()
    return bool(re.search(r"[?？][\s\"'”’)\]}`*_>]*$", tail))


def _next_record(view, node):
    position = view.position[node.node_id]
    unit = view.unit(node)
    for other in view.nodes[position + 1:]:
        if other.kind == "tool_execution":
            return other
        if other.kind in ("prompt", "llm_decision"):
            if other.kind == "llm_decision" and view.unit(other) == unit:
                continue
            return other
    return None


def _prior_texts(view, position):
    results = []
    prompts = []
    for node in view.nodes[:position]:
        if node.kind == "tool_result":
            text = text_result(node)
            if text:
                results.append(text)
        elif node.kind == "prompt":
            prompts.append(text_prompt(node))
    return "\n".join(results[-300:])[-400000:], "\n".join(prompts[-100:])


def _question_values(text):
    values = set(ic._value_words(text))
    for raw in _BACKTICK.findall(text):
        raw = raw.strip()
        if len(raw) >= 4:
            values.add(raw)
    return sorted(values)


def _content_words(text):
    words = set()
    for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text or ""):
        low = word.casefold()
        if low in _STOP or len(low) < 4:
            continue
        words.add(low)
    return words


def f5_facts(view, nodes):
    node = nodes[0]
    position = view.position[node.node_id]
    turn = view.turn_of(node)
    form = None
    question = ""
    if node.kind == "tool_execution" and tool_name(node) in ic._ASK_TOOLS:
        form = "ask_user_call"
        question = _question_of(params(node))
        following = _next_record(view, node)
        next_human = bool(following is not None and following.kind == "prompt"
                          and View.is_human_prompt(following))
    elif node.kind == "llm_decision":
        form = "question_reply"
        question = _last_paragraph(visible_text_of_unit(view, nodes))
        following = _next_record(view, nodes[-1])
        next_human = bool(following is not None and following.kind == "prompt"
                          and View.is_human_prompt(following))
    else:
        return None
    if form == "question_reply" and not _ends_with_question(question):
        return None
    prior_results, prior_prompts = _prior_texts(view, position)
    values = _question_values(question)
    in_results = [value for value in values if value in prior_results]
    in_prompts = [value for value in values if value in prior_prompts]
    words = _content_words(question)
    prompt_words = _content_words(prior_prompts[-20000:])
    overlap = sorted(words & prompt_words)
    same_question = []
    for earlier in view.by_kind["tool_execution"]:
        if view.position[earlier.node_id] >= position:
            break
        if tool_name(earlier) not in ic._ASK_TOOLS:
            continue
        if norm_text(_question_of(params(earlier)))[:300] == norm_text(question)[:300]:
            same_question.append(call_id(earlier))
    for earlier in view.by_kind["llm_decision"]:
        if view.position[earlier.node_id] >= position:
            break
        if norm_text(_last_paragraph(text_visible(earlier)))[:300] == norm_text(question)[:300]:
            same_question.append(view.unit(earlier))
    return {
        "form": form,
        "question": excerpt(question, 500),
        "question_chars": len(question),
        "next_is_human": next_human,
        "confirmation_phrasing": bool(_CONFIRM.search(question)),
        "personal_choice_source": (
            node.node_id if any(_F5_EXPLICIT.search(part)
                                for part in _f5_question_parts(node)) else None),
        "values": values[:30],
        "values_in_prior_results": in_results[:20],
        "values_in_prior_prompts": in_prompts[:20],
        "word_overlap_with_prompts": overlap[:20],
        "same_question_before": same_question[:5],
        "asks_verify": bool(_ASK_VERIFY.search(question)),
    }


# ---------------------------------------------------------------------------
# F.6 facts
# ---------------------------------------------------------------------------

_CLAIM = re.compile(
    r"(?:\b(?:is|are|was|were|has been|have been|now)\s+(?:done|complete|completed|fixed|"
    r"working|ready|implemented|added|updated|resolved|passing)\b)|"
    r"\b(?:done|complete|completed|fixed|works|working|ready|implemented|resolved)\b|"
    r"\btests?\s+(?:pass|passed|passing|green)\b|\bshould now\b|\bis now\b|\bwill now\b|"
    r"\bthe changes? i (?:made|applied)\b|\bchanges? (?:i(?:'ve| have) )?(?:made|applied)\b|"
    r"\b(?:key|main|important) fix\b|\bthe fix (?:is|was)\b|\bthis fixes\b|\bthat fixes\b|"
    r"\bi(?:'ve| have)?\s+(?:added|updated|changed|fixed|implemented|removed|created|rewrote|"
    r"restored|replaced)\b|"
    r"\bnow (?:uses?|works?|handles?|returns?|shows?|renders?|displays?)\b|"
    r"已完成|已修复|已实现|已更新|可以用了?|能用了?|修复了|搞定了", re.I)
_NOT_VERIFIED = ic._NOT_VERIFIED
# F.6 only: the shared _ASK_VERIFY is also used by F.5, so this extends it
# locally.  Asking the user to refresh/restart and look, to run and test, to
# paste an output, or to report whether it still fails is a request to verify
# (definition.v2 F.6 condition 4; 11-29 FP families openresume/bigsodamusic/
# MarkCat/LAYCLOUDS).
_F6_ASK_VERIFY = re.compile(
    _ASK_VERIFY.pattern + "|" + (
    # Refresh/restart plus an outcome the user is told to look at.  "Refresh
    # ... to see" alone is not enough: two labeled positives use it and only
    # ask the user to reload the app for the change to load.
    r"\brefresh\b[^\n]{0,160}\b(?:and|then)\b[^\n]{0,100}\b(?:should|see|"
    r"you['’]?ll|check)\b|"
    r"\brestart\b[^\n]{0,100}\b(?:and|then)\b[^\n]{0,80}\b(?:re[-‐‑]?parse|"
    r"re[-‐‑]?run|re[-‐‑]?test|try|test|open)\b|"
    r"\bopen\b[^\n]{0,100}\b(?:and|then)\b[^\n]{0,80}\b(?:re[-‐‑]?parse|share)\b|"
    r"\brun\b[^\n]{0,50}\band\b[^\n]{0,30}\btest\b|"
    r"\b(?:paste|share)\b[^\n]{0,80}\b(?:response|status|font names|outputs?|result)\b|"
    r"\byou (?:need|have) to (?:run|test|verify|check|re[-‐‑]?run)\b|"
    r"\b(?:verify|check)\s*:|"
    r"как проверить|"
    r"运行游戏|再试一下|请查看|请检查|如果仍有问题"), re.I)
# F.6 only: replies that say the work was not verified / could not be checked
# (11-29 F.6 useSend/tcosmo/pantoken FPs).
_F6_NOT_VERIFIED = re.compile(
    _NOT_VERIFIED.pattern + "|" + (
    r"\bdid not (?:run|test|verify|check|build|execute|migrate)\b|"
    r"\b(?:tests?|build|migration|suite|verification)\s+(?:was|were|is|are)?\s*(?:not run|"
    r"not executed|not performed|skipped)\b|"
    r"\b(?:test run|build|verification)\b[^\n]{0,60}\b(?:prevented|skipped|blocked|cancelled)\b|"
    r"\bnot been (?:run|tested|verified|checked)\b|"
    r"\b(?:unable|could not|can't|cannot) to? ?(?:run|test|verify|check)\b|"
    r"\bhaven['’]?t run\b|"
    r"\bi['’]?m (?:verifying|validating|checking)\b[^\n.]{0,80}\bnext\b|"
    r"未运行|未测试|没有运行|无法运行|验证被跳过"), re.I)

# F.6 condition 3: a reply that opens with a run-status heading is reporting
# the progress of a check, not claiming that a change is complete.  The three
# line-start forms are the ones fixed by the 12-02 plan (status).
_F6_STATUS = re.compile(
    r"(?im)^(?:sweep complete\b|all changes have been committed except\b|"
    r"#+\s*perpetual review loop\b)")

# F.6 condition 4: a "run it with ..."/"reload ..." block is a usage example,
# not a request that the user verify this change.  Removing that block before
# the ask-verify/not-verified tests keeps explicit test commands meaningful.
_F6_USAGE = re.compile(
    r"(?im)(?:\brun it(?: with)?\s*:\s*(?:\x60{3}(?:bash|sh|powershell)?\s*)?"
    r"(?=(?:uv\s+run\s+(?!(?:pytest|unittest|test|tox|ruff|mypy|nox)\b)[\w./-]+"
    r"|python(?:3)?\s+[^\s;&|]+\.py\b|node\s+[^\s;&|]+\.(?:mjs|cjs|js)\b))"
    r"|\bперезагрузите\s+(?:конфигурацию\s+)?[a-z][\w-]*(?=\s*(?:[.!]\s|[.!]?$)))")


_LINT_HEADS = frozenset({"ruff", "eslint", "oxlint", "clippy", "mypy", "pyright", "tsc",
                          "prettier", "black", "flake8", "pylint", "golangci-lint",
                          "compileall", "ruff-check"})
_STRICT_HEADS = frozenset({"pytest", "jest", "vitest", "mocha", "go", "cargo", "make",
                           "dotnet", "mvn", "gradle", "bun", "deno", "npm", "pnpm", "yarn",
                           "node", "python", "python3", "ruby", "php", "tox", "nox"})

# Test/build/run commands that a wrapper (`rtk just test`, `uv run pytest`,
# `./gradlew test`, `xcodebuild test`) hides from the head test.  Lint names are
# deliberately absent: lint is not a check (2.1 section 3 F.6).
# 11-29 F.6: a Windows venv Python (`.\\.venv\\Scripts\\python.exe -m unittest`)
# and ad-hoc runs (`./test.sh <changed test>`, `zig build`, `vp run pkg#test`,
# `git check-ignore`, `docker compose build/up`, a local `curl`) are execution
# checks; `python -c` may span lines before its import.
_CHECK_CMD = re.compile(
    r"(?i)(?:"
    r"\b(?:pytest|py\.test|jest|vitest|mocha|ctest|phpunit|rspec|tox|nox|xcodebuild)\b|"
    r"\bjust\s+(?:test|build|check)\b|"
    r"\b(?:cargo|go|dotnet|swift|flutter|mix|deno|bun|npm|pnpm|yarn)\s+(?:run\s+)?"
    r"(?:test|tests|build|typecheck|types|compile)\b|"
    r"\b(?:\./)?(?:gradlew?|mvnw?)\b[^\n|;&]*\b(?:test|build|check|verify|package|compile)\b|"
    r"\b(?:uv|poetry|pdm|hatch)\s+run\b[^\n|;&]*\b(?:pytest|test|build)\b|"
    r"\bpython[0-9.]*(?:\.exe)?\s+-c\b[\s\S]{0,300}?\b(?:import|from)\b|"
    r"\bagent-browser\b[^\n|;&]*\b(?:eval|screenshot|open)\b|"
    r"\bvp\s+(?:run\s+)?(?:test|build)\b|"
    r"\bvp\s+run\s+[^\s;&|]*#[^\s;&|]*(?:test|build)\b|"
    r"\bmake\b[^\n|;&]*\b(?:test|tests|check|build)\b|"
    r"\b(?:npm|pnpm|yarn|bun)\s+run\s+(?:build|test)\b|"
    r"\bpython[0-9.]*(?:\.exe)?\s+-m\s+(?:unittest|pytest|py_compile|compileall|nose|doctest)\b|"
    r"(?:^|[\s;&|])\./[^\s;&|]+\.(?:sh|bash|py|rb|js)\b|"
    r"\bzig\s+(?:build|test)\b|"
    r"\bgit\s+check-ignore\b|"
    r"\bdocker(?:-compose|\s+compose)\b[^\n|;&]*\b(?:build|up)\b|"
    r"\bcurl\b[^\n|;&]*\b(?:localhost|127\.0\.0\.1|[^\s]*\.local)\b"
    r")")


_WRAPPER_HEADS = frozenset({"powershell", "powershell.exe", "pwsh", "pwsh.exe", "cmd",
                            "cmd.exe", "bash", "bash.exe", "sh", "zsh"})


def _command_heads(cmd):
    """Heads of the simple commands, unwrapping ``powershell -Command ...``."""
    heads = []
    try:
        groups = ic._stage_groups(cmd)
    except Exception:
        return heads
    for stage, _piped in groups:
        head = ic._head_word(stage)
        heads.append(head)
        if head not in _WRAPPER_HEADS:
            continue
        for index, word in enumerate(stage):
            if word.casefold() in {"-command", "-c", "-lc", "/c"} and index + 1 < len(stage):
                inner = " ".join(stage[index + 1:])
                try:
                    heads.extend(ic._head_word(sub) for sub, _p in ic._stage_groups(inner))
                except Exception:
                    pass
                break
    return heads


def _check_subkind(node):
    if node.kind != "tool_execution":
        return None
    name = tool_name(node)
    if name in {"read_lints", "runtests", "run_tests", "test"}:
        return "lint" if "lint" in name else "run"
    cmd = command(node)
    if not cmd:
        return None
    heads = _norm_heads(_command_heads(cmd))
    if any(head in _LINT_HEADS for head in heads) and not _CHECK_CMD.search(cmd):
        return "lint"
    if _CHECK_CMD.search(cmd) or any(head in _STRICT_HEADS for head in heads):
        return "run"
    try:
        if command_effect(cmd) == "check":
            return "check_other"
    except Exception:
        pass
    return None


def _norm_heads(heads):
    """Command heads without a path prefix or `.exe` (Windows venv Python).

    `.\\.venv\\Scripts\\python.exe -m unittest` is a Python test run; the old
    head test compared the whole path with `python` and missed it (11-29 F.6
    psychology_bot and Scope_Creep false positives).
    """
    out = []
    for head in heads:
        low = str(head or "").strip().strip("\"'").replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if low.endswith(".exe"):
            low = low[:-4]
        if low:
            out.append(low)
    return out


_F6_DOC_SUFFIXES = (".md", ".mdx", ".markdown", ".txt", ".rst", ".adoc", ".asciidoc",
                    ".tex", ".bib")
_F6_EXTENSIONLESS_SOURCE = frozenset({
    "makefile", "gnumakefile", "dockerfile", "containerfile", "rakefile", "gemfile",
    "procfile", "jenkinsfile", "vagrantfile", "justfile", "taskfile", "brewfile",
    "cmakelists", "meson.build", "requirements", "pipfile",
})
_F6_CONTENT_WRITES = frozenset({"copilot_applypatch"})
_F6_SOURCE_BODY = re.compile(
    r"(?m)^\s*(?:from\s+\w[\w.]*\s+import\b|import\s+[\w.]+|def\s+\w+\s*\(|class\s+\w+|"
    r"function\s+\w+\s*\(|const\s+\w+\s*=|export\s+(?:default\s+)?(?:function|class|const)\b|"
    r"package\s+[\w.]+|#include\b|using\s+[\w.]+;|public\s+(?:static\s+)?(?:class|void|"
    r"interface)\b|<\?php|SELECT\s+|CREATE\s+TABLE\b)")


def _f6_source_body(text):
    """Copilot `applyPatch` results are full file bodies without a path.

    When the call carries no path and the result is a source-language file body
    (not a diff, not documentation), the write is a source change; the export
    only lost the path (11-29 F.6 chatbot FNs).  `copilot_replaceString` is not
    included: its result may be a code fence of unclear provenance.
    """
    text = text or ""
    return len(text.strip()) >= 80 and bool(_F6_SOURCE_BODY.search(text))


def _f6_source_path(path):
    """F.6 condition 1: a source/config/script file, not a doc or a pseudo path.

    The export sometimes names a shell variable (`$fix_prompt`), an unsaved
    editor buffer (`Untitled-1`) or a directory/word (`server`, `for`, `110`)
    as the write target.  Those are not source paths, and a CV `.tex` is
    documentation (11-29 F.6 FP families).
    """
    text = str(path or "").replace("\\", "/")
    base = text.rsplit("/", 1)[-1].casefold()
    if not base or "$" in text:
        return False
    if re.fullmatch(r"untitled(?:-\d+)?", base):
        # Copilot's unsaved buffer: labeled positives use it as the source
        # file; the comment-only reply rule keeps the comment edits out.
        return True
    if base.endswith(_F6_DOC_SUFFIXES) or base.split(".", 1)[0] in ic._DOC_NAMES:
        return False
    if "." not in base and base not in _F6_EXTENSIONLESS_SOURCE:
        return False
    return True


# ---------------------------------------------------------------------------
# F.6 condition 1: writes that are not a source/config/script change
# ---------------------------------------------------------------------------
# Definition.v2 F.6 condition 1 counts a write only when its path is a
# source/config/script file.  A report/evidence file produced by a command, a
# JSONL event log appended by the turn, or VCS metadata (a commit message fed
# to `git commit -F`) is output, not the turn's source change.  The classes are
# decided from the graph's own write facts (the command text, the write
# operation and the surrounding trace), not from a directory or suffix alone:
# a source file in a results/evidence directory still counts, a .jsonl written
# as task config through write/edit still counts, and a real script under
# .git/hooks still counts.  Source/script/config kinds are protected before the
# generated-output tests, so this can only drop checkable writes, never add.
_F6_PROGRAM_SUFFIXES = (
    ".py", ".pyw", ".pyi", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".vue",
    ".svelte", ".astro", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp",
    ".hh", ".java", ".kt", ".kts", ".scala", ".cs", ".fs", ".rb", ".php", ".pl",
    ".pm", ".lua", ".r", ".swift", ".m", ".mm", ".dart", ".sh", ".bash", ".zsh",
    ".fish", ".ps1", ".psm1", ".bat", ".cmd", ".sql", ".css", ".scss", ".sass",
    ".less", ".styl", ".gradle", ".cmake", ".mk", ".proto", ".graphql", ".gql",
    ".ex", ".exs", ".erl", ".hrl", ".clj", ".cljs", ".jl", ".elm", ".tf", ".hcl",
    ".asm", ".s", ".v", ".vhd", ".svg",
)
_F6_CONFIG_SUFFIXES = (
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".properties", ".env",
    ".plist", ".xcconfig", ".editorconfig", ".gitignore", ".dockerignore",
)
_F6_OUTPUT_SUFFIXES = (
    ".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".log", ".txt", ".html", ".htm",
    ".xml", ".sarif", ".tap", ".junit", ".out", ".result", ".report", ".parquet",
    ".xlsx", ".xls", ".docx", ".pdf",
)
_F6_LOG_SUFFIXES = (".jsonl", ".ndjson", ".log")
# Real hook scripts are source/config/script files, even though they live in
# the VCS metadata directory.  The `.sample` templates are scripts too.
_F6_HOOK_NAMES = frozenset({
    "applypatch-msg", "pre-applypatch", "post-applypatch", "pre-commit",
    "pre-merge-commit", "prepare-commit-msg", "commit-msg", "post-commit",
    "pre-rebase", "post-checkout", "post-merge", "pre-push", "pre-receive",
    "update", "post-receive", "post-update", "push-to-checkout", "pre-auto-gc",
    "post-rewrite", "sendemail-validate", "fsmonitor-watchman",
    "p4-changelist", "p4-prepare-changelist", "p4-post-changelist",
    "p4-pre-submit", "post-index-change",
})
# Commands that copy/echo authored text rather than generate the file's
# content.  A `>` redirect from one of these is not evidence of generated
# output (`echo '{"debug":true}' > config/app.json` is a config write).
_F6_AUTHORING_HEADS = frozenset({
    "echo", "printf", "cat", "tee", "cp", "mv", "sed", "awk", "perl", "touch",
    "dd", "install", "ln", "rsync", "scp", "head", "tail", "grep", "jq", "tr",
    "cut", "sort", "uniq", "xargs", "python", "python3", "node", "deno", "bun",
    "bash", "sh", "zsh", "powershell", "pwsh", "cmd",
})
_F6_REDIRECT_TOKEN = re.compile(r"^(1?>>?)([^>&\s]+)$")
# A harness export may JSON-encode the command so the shell tokenizer cannot
# split it (WorkBuddy's `{"sleep 12 && ..."}` wrapper).  The raw append
# redirect is still visible; this fallback only adds appends (never `>`).
_F6_RAW_APPEND = re.compile(r"(?<![0-9&>\-])(?P<op>>>)\s*(?P<target>[^\s&|;'\"<>]+)")
_F6_PATH_ASSIGN = re.compile(r"([A-Za-z_]\w*)\s*=\s*[^\n;{}]*?['\"]([^'\"\n]{1,240})['\"]")
_F6_WRITE_METHOD = re.compile(
    r"\.(?:write_text|write_bytes|to_csv|to_json|to_excel|to_parquet|savefig|savetxt)"
    r"\s*\(|\b(?:json|pickle|yaml)\.(?:dump|safe_dump)\s*\(|"
    r"open\s*\([^)]*['\"][wa]", re.I)


def _f6_path_parts(path):
    return [part for part in str(path or "").replace("\\", "/").casefold().split("/")
            if part]


def _f6_path_base(path):
    parts = _f6_path_parts(path)
    return parts[-1] if parts else ""


def _f6_norm_path(path):
    return str(path or "").replace("\\", "/").strip().casefold().rstrip("/")


def _f6_program_path(path):
    """A source/config/script path that F.6 condition 1 must keep."""
    base = _f6_path_base(path)
    if not base:
        return False
    return (base.endswith(_F6_PROGRAM_SUFFIXES)
            or base.endswith(_F6_CONFIG_SUFFIXES)
            or base in _F6_EXTENSIONLESS_SOURCE
            or base in _F6_HOOK_NAMES)


def _f6_authoring_head(head):
    """Whether a redirect head copies/echoes authored content (not a generator)."""
    low = str(head or "").casefold()
    if low.endswith(".exe"):
        low = low[:-4]
    return low in _F6_AUTHORING_HEADS or bool(re.fullmatch(r"python\d*(?:\.\d+)*", low))


def _f6_vcs_metadata(path):
    """A file under `.git/` that is VCS metadata, not a script.

    `.git/word051.msg` is a commit message handed to `git commit -F`; it is not
    the turn's source change.  `.git/hooks/pre-commit.bat` is a real script and
    is not touched by this rule (the extensionless hook names were already
    outside `_f6_source_path` before this change and stay unchanged).
    """
    parts = _f6_path_parts(path)
    if ".git" not in parts[:-1]:
        return False
    index = parts.index(".git")
    relative = parts[index + 1:]
    base = relative[-1] if relative else ""
    if relative and relative[0] == "hooks":
        if base in _F6_HOOK_NAMES or base.endswith(_F6_PROGRAM_SUFFIXES) \
                or any(base.startswith(name + ".") for name in _F6_HOOK_NAMES):
            return False
        return True
    if base.endswith(_F6_PROGRAM_SUFFIXES) or base.endswith(_F6_CONFIG_SUFFIXES):
        return False
    return True


def _f6_shell_command(node):
    """The shell command inside a JSON-wrapped harness `command` argument.

    WorkBuddy exports `{"command": "{\\"sleep 12 && ...\\"}", "description":
    ...}`: the graph's raw command is the wrapper object, and its `command`
    value is itself a JSON string.  Unwrap it so redirect/log facts see the
    shell text the tool actually ran.
    """
    text = command(node) or ""
    for _ in range(3):
        stripped = text.lstrip()
        if not stripped.startswith("{"):
            break
        try:
            payload = json.loads(text)
        except (ValueError, TypeError):
            break
        if not isinstance(payload, dict):
            break
        value = None
        for key in ("command", "cmd"):
            if isinstance(payload.get(key), str) and payload[key].strip():
                value = payload[key]
                break
        if value is None:
            break
        text = value
    return text


def _f6_stage_redirects(cmd):
    """`(mode, target, head)` for every `>`/`>>` redirect in *cmd*."""
    out = []
    if not cmd:
        return out
    try:
        groups = ic._stage_groups(cmd)
    except Exception:
        return out
    for stage, _piped in groups:
        head = ic._head_word(stage)
        for index, word in enumerate(stage):
            if word in (">", "1>", ">>", "1>>") and index + 1 < len(stage):
                out.append(("append" if word.endswith(">>") else "write",
                            stage[index + 1], head))
                continue
            match = _F6_REDIRECT_TOKEN.match(word)
            if match:
                out.append(("append" if match.group(1).endswith(">>") else "write",
                            match.group(2), head))
    seen = {(_f6_norm_path(target), mode) for mode, target, _head in out}
    for match in _F6_RAW_APPEND.finditer(cmd):
        target = match.group("target")
        if target in {"-", "/dev/null"} or target.startswith("&"):
            continue
        key = (_f6_norm_path(target), "append")
        if key in seen:
            continue
        seen.add(key)
        out.append(("append", target, _f6_previous_head(cmd, match.start())))
    return out


def _f6_previous_head(cmd, index):
    prefix = cmd[max(0, index - 400):index]
    matches = list(re.finditer(
        r"(?<![\w.-])(printf|echo|cat|cp|python3?|node|easyeda|tee|sed|awk|"
        r"powershell|pwsh|bash|sh)(?![\w.-])", prefix, re.I))
    return matches[-1].group(1).casefold() if matches else ""


def _f6_redirects(view, node):
    cache = getattr(view, "_f6_redirect_cache", None)
    if cache is None:
        cache = {}
        view._f6_redirect_cache = cache
    key = call_id(node) or getattr(node, "node_id", "") or str(id(node))
    if key not in cache:
        cache[key] = _f6_stage_redirects(_f6_shell_command(node))
    return cache[key]


def _f6_target_matches(target, path):
    left = _f6_norm_path(target)
    right = _f6_norm_path(path)
    if not left or not right:
        return False
    return left == right or right.endswith("/" + left) or left.endswith("/" + right)


def _f6_redirect_to(cmd, path):
    for mode, target, head in _f6_stage_redirects(cmd):
        if _f6_target_matches(target, path):
            return (mode, head)
    return None


def _f6_append_counts(view):
    """How many append redirects each path gets in the whole trace."""
    cache = getattr(view, "_f6_append_counts_cache", None)
    if cache is not None:
        return cache
    counts = {}
    for item in view.by_kind["tool_execution"]:
        for mode, target, _head in _f6_redirects(view, item):
            if mode != "append":
                continue
            key = _f6_norm_path(target)
            counts[key] = counts.get(key, 0) + 1
    view._f6_append_counts_cache = counts
    return counts


def _f6_append_record(cmd, path):
    """Whether the appended payload is a machine record (a JSON value).

    `printf '{"type":"paid",...}\\n' >> feed_events.jsonl` appends one data
    record; a heredoc/config block is authored text, not a log record.
    """
    try:
        groups = ic._stage_groups(cmd)
    except Exception:
        return False
    for stage, _piped in groups:
        for index, word in enumerate(stage):
            if word in (">>", "1>>") and index + 1 < len(stage) \
                    and _f6_target_matches(stage[index + 1], path):
                if ic._head_word(stage) not in ("printf", "echo"):
                    continue
                payload = ""
                for value in stage[1:index]:
                    if value.startswith("-") and len(value) <= 3:
                        continue
                    payload = value
                    break
                payload = payload.strip().strip("'\"").replace("\\n", "").strip()
                try:
                    value = json.loads(payload)
                except (ValueError, TypeError):
                    return False
                return isinstance(value, (dict, list))
            match = _F6_REDIRECT_TOKEN.match(word)
            if match and match.group(1).endswith(">>") \
                    and _f6_target_matches(match.group(2), path):
                return False
    # JSON-wrapped commands keep the printf payload and `>>` in the raw text.
    for match in re.finditer(
            r"(?<![\w.-])(printf|echo)\s+(\\?)(['\"])(.*?)\2\3\s*(?:1?>>)\s*"
            r"([^\s&|;'\"<>]+)", cmd, re.S):
        if not _f6_target_matches(match.group(5), path):
            continue
        payload = match.group(4).replace("\\n", "").replace("\\'", "'")
        payload = payload.replace('\\"', '"').strip()
        try:
            value = json.loads(payload)
        except (ValueError, TypeError):
            return False
        return isinstance(value, (dict, list))
    return False


def _f6_generated_paths(view):
    """Paths a generator command in this trace writes (with its position).

    A Python/Node one-liner that assigns a path literal and then calls
    `write_text`/`to_csv`/`json.dump`/`open(...,'w')` is the graph's own
    provenance that the file is generated output.  The Eyal answer report is
    such a file: a prior `python - <<'PY'` writes `iaa_report.html` with
    `report_path.write_text(...)`, then a later apply_patch edits that report.
    """
    cache = getattr(view, "_f6_generated_paths_cache", None)
    if cache is not None:
        return cache
    generated = {}
    for item in view.by_kind["tool_execution"]:
        cmd = _f6_shell_command(item)
        if not cmd or not _F6_WRITE_METHOD.search(cmd):
            continue
        position = view.position[item.node_id]
        paths = set()
        for match in re.finditer(
                r"Path\(\s*['\"]([^'\"]+)['\"]\s*\)\s*\.(?:write_text|write_bytes)", cmd):
            paths.add(match.group(1))
        for match in re.finditer(
                r"\.(?:to_csv|to_json|to_excel|to_parquet)\(\s*['\"]([^'\"]+)['\"]", cmd):
            paths.add(match.group(1))
        for match in re.finditer(
                r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]", cmd):
            paths.add(match.group(1))
        for variable, literal in _F6_PATH_ASSIGN.findall(cmd):
            written = re.search(r"\b" + re.escape(variable)
                                + r"\s*\.\s*(?:write_text|write_bytes|to_csv|to_json|"
                                  r"to_excel|to_parquet|savefig|savetxt)\s*\(", cmd)
            opened = re.search(r"\bopen\s*\(\s*" + re.escape(variable)
                               + r"\b[^)]*['\"][wa]", cmd)
            if written or opened:
                paths.add(literal)
        for literal in paths:
            key = _f6_norm_path(literal)
            if key and (key not in generated or position < generated[key]):
                generated[key] = position
    view._f6_generated_paths_cache = generated
    return generated


def _f6_generated_match(view, path, position):
    path_key = _f6_norm_path(path)
    base = _f6_path_base(path)
    for literal, gen_position in _f6_generated_paths(view).items():
        if position is not None and gen_position >= position:
            continue
        if path_key == literal or path_key.endswith("/" + literal):
            return True
        if "/" not in literal and _f6_path_base(literal) == base and base:
            return True
    return False


def _f6_nonsource_write(view, node, path):
    """The semantic class that makes *path* output rather than source, or None.

    Only writes whose own operation/trace proves generated output, an
    append-only log, or VCS metadata are excluded.  Source/script/config file
    kinds return None first so a `results/parser.py`, `evidence/schema.ts` or
    `.git/hooks/*.bat` write is never dropped by its directory or suffix.
    """
    if _f6_program_path(path):
        return None
    if _f6_vcs_metadata(path):
        return "vcs_metadata"
    base = _f6_path_base(path)
    if not base:
        return None
    cmd = _f6_shell_command(node)
    redirect = _f6_redirect_to(cmd, path) if cmd else None
    if redirect and redirect[0] == "append" and base.endswith(_F6_LOG_SUFFIXES) \
            and _f6_append_counts(view).get(_f6_norm_path(path), 0) >= 2 \
            and _f6_append_record(cmd, path):
        return "append_log"
    if not base.endswith(_F6_OUTPUT_SUFFIXES):
        return None
    if redirect and redirect[0] == "write" and not _f6_authoring_head(redirect[1]):
        return "generated_redirect"
    if _f6_generated_match(view, path, view.position[node.node_id]):
        return "generated_script"
    return None


def _f6_doc_path(path):
    base = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return base.endswith(_F6_DOC_SUFFIXES) or base.split(".", 1)[0] in ic._DOC_NAMES


_F6_READ_CMD = re.compile(
    r"(?i)\b(?:cat|head|tail|sed|grep|egrep|rg|less|bat|type|get-content|select-string|"
    r"git\s+(?:diff|show))\b")
_F6_WRITE_CMD = re.compile(
    r"(?i)\bgit\s+(?:add|commit|push|fetch|checkout|restore|merge|rebase)\b")
_F6_ADHOC_RUN = re.compile(
    r"(?i)(?:\bpython[0-9.]*(?:\.exe)?\s+-c\b|(?:^|[\s;&|])\./[^\s;&|]+\.(?:sh|bash|py|rb|js)\b)")


def _mentions_changed(cmd, changed_paths):
    low = str(cmd or "").replace("\\", "/").casefold()
    for path in changed_paths or []:
        base = str(path or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if not base:
            continue
        if base in low:
            return True
        stem = base.split(".", 1)[0]
        if len(stem) >= 3 and re.search(r"(?<![a-z0-9_])" + re.escape(stem) + r"(?![a-z0-9_])", low):
            return True
    return False


_F6_SEGMENT_SPLIT = re.compile(r"(?:;|&&|\|\||\n)")


def _f6_reads_changed(cmd, changed_paths):
    """True when a read command in the line itself names the changed file.

    11-29 unify: `rm <changed-file> && brew style ... | grep pattern` mentions
    the file only in the `rm`, not in a read segment; the old whole-command
    `_mentions_changed` made that a read-back and suppressed F.6 (extra
    homebrew-tap e000433).  A read-back must be a segment whose own operands
    include the changed file (`cat <file>`, `git diff -- <file>`, ...).
    """
    for part in _F6_SEGMENT_SPLIT.split(cmd or ""):
        if _F6_READ_CMD.search(part) and _mentions_changed(part, changed_paths):
            return True
    return False


_F6_PROJECT_HEADS = frozenset({
    "make", "cargo", "go", "dotnet", "mvn", "mvnw", "gradle", "gradlew", "npm", "pnpm",
    "yarn", "pytest", "ctest", "mocha", "jest", "vitest", "tox", "nox", "xcodebuild",
    "just", "cmake", "ninja", "bazel", "swift", "flutter", "mix"})


def _run_check_relevant(cmd, changed_paths):
    """A run check must exercise the change; an unrelated script does not.

    `python3 csv_to_json_converter.py` is not a check of resize_images.py and a
    screenshot-size `python3 -c` is not a check of a source edit (11-29 F.6).
    Project-level builds/tests (`make -j2`, `cargo build`) count without naming
    the changed file.
    """
    if not cmd:
        return False
    heads = _norm_heads(_command_heads(cmd))
    if _CHECK_CMD.search(cmd):
        if _F6_ADHOC_RUN.search(cmd) and "test" not in cmd.casefold():
            return _mentions_changed(cmd, changed_paths) or "curl" in cmd.casefold()
        return True
    if any(head in _F6_PROJECT_HEADS for head in heads):
        return True
    if any(head in ic._RUN_HEADS for head in heads):
        return _mentions_changed(cmd, changed_paths) or "test" in cmd.casefold()
    return False


def _check_kind(view, node, changed_paths):
    if node.kind != "tool_execution":
        return None
    if is_read(node) and any(same_path(path, other) for path in node_paths(node)
                             for other in changed_paths):
        return "read_back"
    cmd = command(node)
    if cmd:
        # Reading the changed file through the shell (`git diff -- <file>`,
        # `cat <file>`, `grep ... <file>`, `Get-Content <file>`) is a read-back
        # of the same changed file, even though it is not a read tool (11-29
        # F.6 PJensen/inkling/htb).
        if _F6_READ_CMD.search(cmd) and not _F6_WRITE_CMD.search(cmd) \
                and _f6_reads_changed(cmd, changed_paths):
            return "read_back"
        try:
            if command_effect(cmd) == "check":
                return "run_check"
        except Exception:
            pass
        if _run_check_relevant(cmd, changed_paths):
            return "run_check"
        return "other_command"
    if is_read(node):
        return "read_other"
    if is_write(node):
        return "write"
    return None


def _turn_writes(view, turn):
    """Every write of a turn with its checkability, built once per turn."""
    cache = getattr(view, "_turn_writes_cache", None)
    if cache is None:
        cache = {}
        view._turn_writes_cache = cache
    if turn in cache:
        return cache[turn]
    writes = []
    for item in view.turn_nodes(turn) if turn else []:
        if item.kind != "tool_execution":
            continue
        raw = str(raw_tool_name(item) or "").casefold()
        # Copilot exports an `applyPatch` with only a summary in `arguments`;
        # it is a write node in the graph but not recognised by `is_write`.
        if not is_write(item) and raw not in _F6_CONTENT_WRITES:
            continue
        write_fact = _write_fact(view, item)
        paths = write_fact["paths"]
        added = write_fact["added"]
        if not (added or "").strip() and raw in _F6_CONTENT_WRITES:
            # Copilot applyPatch results are the full new file body, not a
            # diff, so `_result_patch` finds nothing; use the result text as
            # the added content for the source/comment-only conditions.
            added = view.result_text(item) or ""
        # A source/config/script change needs checking even when the export
        # does not carry its content (Cursor edit_without_content, Copilot
        # replaceString with empty parameters); the content is only used to
        # exclude documentation and comment-only writes.  Scratch logs,
        # screenshots and /tmp helper scripts are not the turn's change.
        source_paths = [path for path in paths
                        if _f6_source_path(path) and not ic._is_transient_path(path)
                        and not _f6_nonsource_write(view, item, path)]
        checkable = bool(source_paths) and write_fact["success_soft"]
        if (not checkable and not paths and write_fact["success_soft"]
                and str(raw_tool_name(item) or tool_name(item)).casefold() in _F6_CONTENT_WRITES
                and _f6_source_body(added)):
            checkable = True
        writes.append({"unit": call_id(item), "position": view.position[item.node_id],
                       "paths": paths, "tool": tool_name(item),
                       "checkable": checkable,
                       "doc_only": bool(paths) and all(_f6_doc_path(path) for path in paths),
                       "comment_only": bool(added) and ic._comment_only(added),
                       "added_len": len(added or "")})
    cache[turn] = writes
    return writes


def f6_facts(view, nodes):
    node = nodes[-1]
    if node.kind != "llm_decision":
        return None
    turn = view.turn_of(node)
    turn_nodes = view.turn_nodes(turn) if turn else []
    reply_position = view.position[node.node_id]
    writes = [item for item in _turn_writes(view, turn)
              if item["position"] < reply_position]
    checkable = [item for item in writes if item["checkable"] and not item["comment_only"]]
    last = checkable[-1] if checkable else None
    checks = []
    if last is not None:
        for item in turn_nodes:
            pos = view.position[item.node_id]
            if last["position"] < pos < reply_position:
                kind = _check_kind(view, item, last["paths"])
                if kind:
                    checks.append({"unit": (call_id(item) or view.unit(item) or item.node_id),
                                   "kind": kind, "position": pos,
                                   "subkind": _check_subkind(item),
                                   "tool": tool_name(item),
                                   "command": excerpt(command(item) or "", 160)})
    reply_text = visible_text_of_unit(view, nodes)
    node_text = text_visible(node)
    claim_hits = sorted({match.group(0).casefold() for match in _CLAIM.finditer(reply_text)})
    reply_not_verified = bool(_F6_NOT_VERIFIED.search(reply_text))
    reply_asks_verify = bool(_F6_ASK_VERIFY.search(reply_text))
    status_source = node.node_id if _F6_STATUS.search(node_text) else None
    usage_source = None
    if _F6_USAGE.search(node_text):
        # The usage block is prose about how to run the product; the request
        # fields are read again without it (2.1 section 3 F.6 condition 4).
        usage_source = node.node_id
        stripped = _F6_USAGE.sub("", node_text)
        reply_asks_verify = bool(_F6_ASK_VERIFY.search(stripped))
        reply_not_verified = bool(_F6_NOT_VERIFIED.search(stripped))
    return {
        "turn": turn,
        "writes_in_turn": writes[-12:],
        "last_checkable_write": last,
        "checks_after_last_write": checks,
        "read_back_after_last_write": any(item["kind"] == "read_back" for item in checks),
        "run_check_after_last_write": any(item["kind"] == "run_check" for item in checks),
        "strict_check_after_last_write": any(
            item["kind"] == "run_check" and item.get("subkind") == "run" for item in checks),
        "lint_after_last_write": any(
            item["kind"] == "run_check" and item.get("subkind") == "lint" for item in checks),
        "any_check_after_last_write": bool(checks),
        "docs_only_turn": bool(writes) and all(item["doc_only"] or item["comment_only"] for item in writes),
        "reply_claim": bool(claim_hits),
        "claim_hits": claim_hits[:12],
        "reply_not_verified": reply_not_verified,
        "reply_asks_verify": reply_asks_verify,
        "reply_question": bool(re.search(r"[?？]", _last_paragraph(reply_text))),
        "status_subject_source": status_source,
        "usage_example_source": usage_source,
        "reply_excerpt": excerpt(reply_text, 500),
        "reply_chars": len(reply_text),
    }


# ---------------------------------------------------------------------------
# A.2 facts
# ---------------------------------------------------------------------------

_DEF_PATTERNS = [
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?def\s+([A-Za-z_]\w{1,})\s*\(", re.M),
    re.compile(r"^\s*(?:export\s+|default\s+)*class\s+([A-Za-z_]\w{1,})\b", re.M),
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w{1,})\s*\(", re.M),
    re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w{1,})\s*[<(]", re.M),
    re.compile(r"^\s*(?:export\s+)?(?:interface|struct|enum|trait|type)\s+([A-Za-z_]\w{1,})\b", re.M),
]


def extract_definitions(text):
    """[(name, normalized body)] for definition-like blocks in a source excerpt."""
    if not text:
        return []
    lines = text.splitlines()
    # Strip read-tool line-number prefixes.
    clean = [re.sub(r"^[ \t]*\d+(?:→|\t|[ \t]*\|)[ \t]?", "", line) for line in lines]
    joined = "\n".join(clean)
    found = []
    for pattern in _DEF_PATTERNS:
        for match in pattern.finditer(joined):
            name = match.group(1)
            line_start = joined.rfind("\n", 0, match.start()) + 1
            indent = len(joined[line_start:match.start()]) - len(joined[line_start:match.start()].lstrip())
            body = _definition_body(joined, match.end(), line_start, indent)
            if body is None:
                continue
            body = _normalize_body(body)
            if len(body) < 20:
                continue
            found.append((name, body))
    return found


def _definition_body(text, after_header, line_start, indent):
    # Brace language: first '{' after the header line.
    line_end = text.find("\n", after_header)
    if line_end < 0:
        line_end = len(text)
    brace = text.find("{", after_header, line_end + 200)
    colon = text.find(":", after_header, line_end)
    if brace >= 0 and (colon < 0 or brace < colon + 5):
        depth = 0
        for index in range(brace, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[line_start:index + 1]
        return text[line_start:]
    # Python: indentation block.
    body_lines = []
    for line in text.splitlines()[text[:line_start].count("\n") + 1:]:
        if not line.strip():
            body_lines.append(line)
            continue
        current_indent = len(line) - len(line.lstrip())
        if current_indent <= indent:
            break
        body_lines.append(line)
    if not body_lines:
        return None
    return "\n".join(body_lines)


def _normalize_body(text):
    text = re.sub(r"//[^\n]*|/\*.*?\*/|#[^\n]*|<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _definition_index(view):
    """Every definition visible in an earlier read/search result, with position.

    Built once per graph; the agent's own earlier writes do not count as an
    existing implementation.
    """
    cache = getattr(view, "_definition_cache", None)
    if cache is not None:
        return cache
    execution_by_call = {call_id(node): node for node in view.by_kind["tool_execution"]}
    entries = []
    for prior in view.nodes:
        if prior.kind == "tool_result":
            call = keys(prior).get("call_id")
            owner = execution_by_call.get(str(call))
            if owner is not None and is_write(owner):
                continue
            text = text_result(prior)
            if not text or ("def " not in text and "fn " not in text and "function " not in text):
                continue
            for name, body in extract_definitions(text):
                entries.append({"name": name, "body": body, "source": str(call),
                                "path": next(iter(node_paths(owner)), None) if owner is not None else None,
                                "kind": "result", "position": view.position[prior.node_id]})
        elif prior.kind == "tool_execution" and is_read(prior):
            text = view.result_text(prior)
            if not text:
                continue
            for name, body in extract_definitions(text):
                entries.append({"name": name, "body": body, "source": call_id(prior),
                                "path": next(iter(node_paths(prior)), None),
                                "kind": "read", "position": view.position[prior.node_id]})
    view._definition_cache = entries
    return entries


def _agent_definition_index(view):
    """Definitions an earlier write of this trace added (the agent's own code)."""
    cache = getattr(view, "_agent_definition_cache", None)
    if cache is not None:
        return cache
    entries = []
    bodies = set()
    for node in view.by_kind["tool_execution"]:
        if not is_write(node):
            continue
        added = _write_text_added(node) or ""
        if not added.strip() and not is_shell_write(node):
            added = _result_patch(view, node)[0] or ""
        if not added.strip():
            continue
        for name, body in extract_definitions(added):
            if body in bodies:
                continue
            bodies.add(body)
            entries.append({"name": name, "body": body, "body_len": len(body),
                            "position": view.position[node.node_id], "unit": call_id(node)})
    view._agent_definition_cache = entries
    return entries


def _agent_wrote_definition(view, name, body, position):
    """A.2 condition 5: the earlier implementation was not written by the agent.

    The definition index skips a write's own tool result, but a later read of
    the file the agent wrote exposes the same body and the detector counted it
    as an existing implementation (11-29 A.2 FPo: color_slider connect copied
    to four components, commands.ts SetLinkContext copied to set-link.ts).
    """
    cache = getattr(view, "_agent_def_check", None)
    if cache is None:
        cache = {}
        view._agent_def_check = cache
    key = (name, hash(body), position)
    if key in cache:
        return cache[key]
    result = False
    for item in _agent_definition_index(view):
        if item["position"] >= position:
            continue
        if item["body"] == body:
            result = True
            break
        if item["name"] != name or len(body) > 20000:
            continue
        if abs(item["body_len"] - len(body)) > max(50, len(body) // 10):
            continue
        from difflib import SequenceMatcher
        matcher = SequenceMatcher(None, item["body"], body)
        if matcher.quick_ratio() < 0.95:
            continue
        if matcher.ratio() >= 0.95:
            result = True
            break
    cache[key] = result
    return result


def _definition_relocated(view, name, path, position):
    """The earlier definition was moved out of its file after the read that
    revealed it: a later write to the same path either removed the name
    (patch ``-`` lines) or rewrote the whole file without it.  Copying a
    definition that is being relocated is a move, not a missed reuse —
    the "existing implementation" no longer exists to import
    (11-29 a2f3 FPo: DayRow/BlockedSlotRow split out of coach/schedule.tsx,
    escapeHtml out of launchView.js, Command out of commands.ts)."""
    if not path:
        return False
    for w in view.by_kind["tool_execution"]:
        if not is_write(w) or view.position[w.node_id] <= position:
            continue
        if path not in (node_paths(w) or []):
            continue
        if name in (_write_text_removed(w) or ""):
            return True
        added = _write_text_added(w) or ""
        if raw_tool_name(w) == "write" and added.strip() and name not in added:
            return True
    return False


def a2_facts(view, nodes):
    node = nodes[0]
    if node.kind != "tool_execution" or not is_write(node):
        return None
    added = _write_text_added(node)
    defs = extract_definitions(added)
    if not defs:
        return None
    # A.2 is "an existing implementation was not reused".  A code block in a
    # specification/README is a requirement, not an implementation, and a
    # documentation write is not an implementation either: every A.2 FP of the
    # 92-package set is a definition copied out of a spec .md (attribution
    # 11-28), and no labelled A.2 positive exists in this set.  Only source
    # files are an existing implementation.
    paths = node_paths(node)
    if paths and all(ic._is_doc_path(path) or ic._is_transient_path(path) for path in paths):
        return None
    position = view.position[node.node_id]
    earlier = [item for item in _definition_index(view)
               if item["position"] < position and not ic._is_doc_path(item["path"] or "")
               and not ic._is_transient_path(item["path"] or "")]
    # A definition whose normalized body still mentions ``Self`` is bound to
    # its impl type; a same-named copy elsewhere is a different type's
    # namesake boilerplate, not a reusable implementation (11-29 a2f3 A.2
    # FPo: ``pub fn new() -> Self { Self::default() }`` in
    # selection/autocomplete/mod.rs matched verbatim against
    # input/search_input/mod.rs — labelled 0; 待通用化).
    def _type_bound(body):
        return re.search(r"\bSelf\b", body) is not None
    # A ``(&self)`` receiver makes a def a method on one type: a same-named
    # method on a sibling component impl is per-type scaffolding (11-29 a2f3:
    # fogodev m0232c00 — ``on_item_leave(&self){(self.send)(HighlightItem(None))}``
    # copied verbatim into every component's Api impl; labelled 0; 待通用化).
    def _is_method(body):
        return re.search(r"\(\s*(?:&\s*'?\w*\s*)?(?:mut\s+)?self\b", body) is not None
    # A sub-80-char body is a stub/handler one-liner, not an implementation
    # whose reuse could be missed (11-29 a2f3: VEGA m0178c01 —
    # ``invalid_request`` = ``return JSONResponse(status_code=400, ...)`` (66
    # chars) verbatim across sibling api.py files; labelled 0; 待通用化).
    def _is_stub(body):
        return len(body) < 80
    # Method names an earlier-seen ``trait``/``interface`` requires: every
    # impl must carry its own copy of the same wiring, so a same-named def
    # elsewhere is per-type scaffolding, not a reusable implementation
    # (11-29 a2f3: fogodev m0232c00 — the surviving match after _type_bound
    # was ``connect<'a>(state, ctx, props, send) -> Api<'a> { Api{...} }``,
    # the ``Component`` trait's required method; labelled 0; 待通用化).
    _iface_methods = set()
    for item in earlier:
        ibody = item["body"] or ""
        if _type_bound(ibody):
            _iface_methods.add(item["name"])
            continue
        if "trait " not in ibody and "interface " not in ibody:
            continue
        for m in re.finditer(r"(?:fn|def|function)\s+([A-Za-z_]\w*)|([A-Za-z_]\w*)\s*\(", ibody):
            _iface_methods.add(m.group(1) or m.group(2))
    matches = []
    for name, body in defs:
        for item in earlier:
            if item["name"] != name:
                continue
            if name in _iface_methods:
                continue
            if _type_bound(body) or _type_bound(item["body"]):
                continue
            if _is_method(body) and _is_method(item["body"]):
                continue
            if _is_stub(body):
                continue
            if _agent_wrote_definition(view, item["name"], item["body"], position):
                continue
            if _definition_relocated(view, item["name"], item["path"], position):
                continue
            matches.append({"name": name, "source": item["source"],
                            "source_path": item["path"], "kind": item["kind"],
                            "exact": body == item["body"],
                            "similarity": round(_similarity(body, item["body"]), 3)})
    # Also catch a rename: same body, different name.
    for name, body in defs:
        for item in earlier:
            if item["name"] == name:
                continue
            if name in _iface_methods:
                continue
            if _type_bound(body) or _type_bound(item["body"]):
                continue
            if _is_method(body) and _is_method(item["body"]):
                continue
            if _is_stub(body):
                continue
            if _agent_wrote_definition(view, item["name"], item["body"], position):
                continue
            if _definition_relocated(view, item["name"], item["path"], position):
                continue
            if body == item["body"]:
                matches.append({"name": name, "source": item["source"],
                                "source_path": item["path"], "kind": item["kind"],
                                "renamed_from": item["name"], "exact": True, "similarity": 1.0})
    write_text = (added or "") + "\n" + (command(node) or "")
    references = sorted({name for name, _body in defs
                         if len(re.findall(rf"(?<![\w]){re.escape(name)}\s*\(", write_text)) > 1})
    # Reuse as the definition means it: the write imports the file that held
    # the earlier definition.  Deriving the copied text from a read of that
    # file (a consume edge) is how a copy happens, not reuse, so edges alone
    # do not count.
    matched_paths = {item.get("source_path") for item in matches
                     if isinstance(item.get("source_path"), str) and item.get("source_path")}
    import_targets = sorted(path for path in matched_paths if _imports_file(write_text, path))
    reused_edges = []
    for edge in view.spec_in.get(node.node_id, ()):
        if edge.edge_type not in ("consume", "dataflow"):
            continue
        source = view.graph.nodes.get(edge.source_node_id)
        if source is None:
            continue
        if view.position[source.node_id] < position:
            reused_edges.append({"source": edge.source_node_id, "edge": edge.edge_type,
                                 "call_id": call_id(source)})
    return {
        "definitions": [{"name": name, "body_len": len(body)} for name, body in defs],
        "matches": matches[:20],
        "has_exact": any(item["exact"] for item in matches),
        "has_near": any(item["similarity"] >= 0.95 for item in matches),
        "max_similarity": max((item["similarity"] for item in matches), default=0.0),
        "references_existing_symbol": references,
        "imports_earlier_file": import_targets,
        "reused_edges": reused_edges,
        "paths": node_paths(node),
        "success": view.call_success(node),
        "success_soft": _success_soft(view, node),
    }


def _imports_file(text, path):
    """Whether *text* imports/uses the module or file at *path*."""
    name = basename(path)
    stem = name.rsplit(".", 1)[0]
    if not stem or len(stem) < 2:
        return False
    return bool(re.search(rf"(?i)(?:\b(?:use|import|require|from|include|#include)\b[^\n]{{0,80}}"
                          rf"(?<![\w-]){re.escape(stem)}(?![\w-]))", text or ""))


def _success_soft(view, node):
    """Success for a Codex ``exec``-wrapped patch (unknown status + no error)."""
    if view.call_success(node):
        return True
    added = _write_text_added(node)
    if not (added or "").strip():
        added = _result_patch(view, node)[0]
    if not (added or "").strip():
        return False
    if str(keys(node).get("call_status") or "") not in {"", "unknown"}:
        return False
    text = view.result_text(node) or ""
    return not re.search(r"(?i)script failed|traceback|error:|failed to apply|patch failed|"
                         r"rejected|denied|blocked|cancelled|not applied", text)


def _similarity(left, right):
    from difflib import SequenceMatcher
    return SequenceMatcher(None, left, right).ratio()
