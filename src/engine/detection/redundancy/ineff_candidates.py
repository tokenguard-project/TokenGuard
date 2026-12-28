"""Shared graph helpers for the low-efficiency detectors (A.2, F.1-F.6).

This module keeps only what the final graph criteria need and what
``ineff_facts.py`` / ``ineff_rules.py`` reuse: node/parameter parsing, path and
write recognition, shell segmentation, the read-only graph view and the
harness tool-contract table.  The detectors themselves and their verdicts live
in ``ineff_rules.py``; ``structural_facts.DETECTOR_ORDER`` is the only entry
point.

The old ``ineff_candidates.compute_ineff_candidates`` entry, the
``pending_model`` marker and ``_MODEL_QUESTION`` are gone: every rule decides
on the graph, exactly as written in 2.1 section 3 F ("11-27 用户同意") and
``bench1123/ineff/definition.v2.md``.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from typing import Any, Iterable

from src.engine.detection.redundancy.result_comparison import result_envelope_output
from src.engine.semantics.shell_words import _segments



_PATCH_FILE = re.compile(r"\*\*\* (?:Update|Add|Delete) File:\s*(\S+)")


_REDIRECT = re.compile(r"(?:^|[^0-9&>\-=])>{1,2}\s*(['\"]?)([^\s&|;'\"<>]+)\1")


_TEE = re.compile(r"\btee\s+(?:-a\s+)?(['\"]?)([^\s&|;'\"<>]+)\1")


_PY_WRITE = re.compile(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]")
# A token with shell/code punctuation is not a path: heredoc and patch bodies
# contain ``>``, ``*``, quotes and braces that the redirect regexes can see.
_NOT_A_PATH = re.compile(r"""[(){};*"'`<>|=#\[\]]""")


def _heredoc_skeleton(command: str) -> str:
    """The command with heredoc bodies removed, so text inside a patch body is
    never mistaken for a redirect, a ``tee`` or a ``sed -i``."""
    try:
        from src.engine.semantics.shell_words import _extract_heredocs
        extracted = _extract_heredocs(command)
        if extracted is not None:
            return extracted[0]
    except Exception:  # pragma: no cover - defensive; a plain regex is enough
        pass
    return command


def _shell_write_targets(command: str | None, cwd: str | None = None) -> list[str]:
    """Paths a shell command writes, including a heredoc ``apply_patch``.

    plan 2.2 F.6: a write made through a command counts, e.g. Codex calling
    apply_patch inside the shell.  The graph's ``evidence_change`` is
    ``unknown`` for those, so the command text is the only evidence.
    """
    if not isinstance(command, str) or not command:
        return []
    found: list[str] = []
    patch = "*** Begin Patch" in command or "*** Update File:" in command or "*** Add File:" in command
    if patch:
        found.extend(match.group(1) for match in _PATCH_FILE.finditer(command))
    skeleton = _heredoc_skeleton(command)
    scan_text = skeleton
    if patch:
        # Everything from the first patch marker on is file content: a ``>``
        # inside the code is not a redirect, and ``*** Update File:`` lines are
        # the only write targets.
        cut = len(scan_text)
        for marker in ("*** Begin Patch", "*** Update File:", "*** Add File:",
                       "*** Delete File:"):
            index = scan_text.find(marker)
            if index >= 0:
                cut = min(cut, index)
        scan_text = scan_text[:cut]
    for pattern in (_REDIRECT, _TEE, _PY_WRITE):
        found.extend(match.group(2) if pattern is not _PY_WRITE else match.group(1)
                     for match in pattern.finditer(scan_text))
    for stage in _stages(scan_text):
        head = _head_word(stage)
        if head in {"set-content", "out-file", "add-content", "new-item"}:
            words = stage[1:]
            target = None
            for index, word in enumerate(words):
                if word.casefold() in {"-path", "-filepath", "-literalpath"} \
                        and index + 1 < len(words):
                    target = words[index + 1]
                    break
            if target is None:
                candidates = [word for word in words if not word.startswith("-")]
                target = next((word for word in candidates if re.search(r"[./\\]", word)),
                              candidates[0] if candidates else None)
            if target:
                found.append(target.strip("'\""))
        elif head == "sed" and any(re.match(r"-[a-zA-Z]*i", word) for word in stage[1:]):
            for word in reversed(stage[1:]):
                if word.startswith("-"):
                    continue
                found.append(word.strip("'\""))
                break
        elif head == "tee":
            continue
    out: list[str] = []
    for path in found:
        if not path or path in {"-", "/dev/null", "&1", "&2"} or path.startswith("&"):
            continue
        if _NOT_A_PATH.search(path) or len(path) > 240 or " " in path or "\t" in path:
            continue
        resolved = _normalize_path(path)
        if cwd and not (resolved.startswith("/") or (len(resolved) > 1 and resolved[1] == ":")):
            resolved = _normalize_path(cwd + "/" + resolved)
        if resolved not in out:
            out.append(resolved)
    return out


def _command_write_text(node) -> str:
    """The text a shell write adds: an apply_patch body or a heredoc body."""
    command = _command(node)
    if not command:
        return ""
    if "*** Begin Patch" in command or "*** Update File:" in command or "*** Add File:" in command:
        return command
    if "<<" in command:
        return command
    return ""


_DOC_SUFFIXES = (".md", ".mdx", ".markdown", ".txt", ".rst", ".adoc", ".asciidoc")


_DOC_NAMES = frozenset({"readme", "changelog", "license", "notice", "authors", "contributing"})


def _keys(node) -> dict:
    return node.entity_keys or {}


def _text_param(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _json_value(raw: Any, default: Any = None) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    if not isinstance(raw, str):
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def _params(node) -> dict:
    payload = _json_value(_keys(node).get("action_detail"), {})
    return payload if isinstance(payload, dict) else {}


def _command(node) -> str | None:
    keys = _keys(node)
    command = keys.get("action_command")
    if isinstance(command, str) and command.strip():
        return command
    for key in ("command", "cmd"):
        value = _params(node).get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list) and value:
            words = [str(part) for part in value]
            # ``bash -lc '<script>'``: the script is what the shell runs.
            if len(words) > 2 and _basename(words[0]).casefold() in {"bash", "sh", "zsh", "dash"} \
                    and words[1] in {"-lc", "-c"}:
                return " ".join(words[2:])
            return " ".join(words)
    return None


def _normalize_path(value: str) -> str:
    text = str(value).strip().strip("\"'").replace("\\", "/")
    while "//" in text:
        text = text.replace("//", "/")
    return text.rstrip("/") or text


def _path_list(raw: Any) -> list[str]:
    value = _json_value(raw)
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [_normalize_path(item) for item in value if isinstance(item, str) and item.strip()]


def _node_paths(node) -> list[str]:
    keys = _keys(node)
    paths: list[str] = []
    for key in ("file_path", "filePath", "notebook_path"):
        if isinstance(keys.get(key), str) and keys[key]:
            paths.append(_normalize_path(keys[key]))
    paths.extend(_path_list(keys.get("write_paths")))
    paths.extend(_path_list(keys.get("evidence_read_paths")))
    for key in ("file_path", "filePath", "path", "notebook_path"):
        value = _params(node).get(key)
        if isinstance(value, str) and value:
            paths.append(_normalize_path(value))
    out: list[str] = []
    for path in paths:
        if path and path not in out:
            out.append(path)
    return out


def _is_shell_write(node) -> bool:
    """A command that writes, proven by its command text (not by a read flag)."""
    keys = _keys(node)
    change = str(keys.get("evidence_change") or "")
    if change == "files":
        return False  # already handled as a typed write
    if change == "none" or keys.get("evidence_observation"):
        return False
    return bool(_shell_write_targets(_command(node), keys.get("cwd")))


def _write_paths(node) -> list[str]:
    """Paths this call writes (tool or shell write)."""
    keys = _keys(node)
    out: list[str] = []
    if keys.get("evidence_change") in ("files", "unknown"):
        for key in ("file_path", "filePath", "notebook_path"):
            if isinstance(keys.get(key), str) and keys[key]:
                out.append(_normalize_path(keys[key]))
        out.extend(_path_list(keys.get("write_paths")))
        for key in ("file_path", "filePath", "notebook_path", "path"):
            value = _params(node).get(key)
            if isinstance(value, str) and value:
                out.append(_normalize_path(value))
    # A command that writes (redirect, tee, apply_patch heredoc).
    if _is_shell_write(node):
        out.extend(_shell_write_targets(_command(node), keys.get("cwd")))
    unique: list[str] = []
    for path in out:
        if path not in unique:
            unique.append(path)
    return unique


def _basename(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def _same_path(left: str, right: str) -> bool:
    left, right = _normalize_path(left).casefold(), _normalize_path(right).casefold()
    if left == right:
        return True
    if _basename(left) != _basename(right):
        return False
    # One record may drop the drive or the leading slash: accept a suffix join.
    if left.endswith("/" + right.lstrip("/")) or right.endswith("/" + left.lstrip("/")):
        return True
    return "/" not in left or "/" not in right


def _paths_overlap(left: Iterable[str], right: Iterable[str]) -> bool:
    left_list, right_list = list(left), list(right)
    return any(_same_path(a, b) for a in left_list for b in right_list)


def _is_doc_path(path: str) -> bool:
    lower = _basename(path).casefold()
    stem = lower.split(".", 1)[0]
    return lower.endswith(_DOC_SUFFIXES) or stem in _DOC_NAMES


def _is_source_path(path: str) -> bool:
    lower = _basename(path).casefold()
    if lower.endswith(_DOC_SUFFIXES) or lower.split(".", 1)[0] in _DOC_NAMES:
        return False
    return True


_TRANSIENT_DIRS = ("/tmp/", "/private/tmp/", "/var/tmp/", "/var/log/", "/.cache/",
                   "/temp/", "/appdata/local/temp/")
_TRANSIENT_SUFFIXES = (".log", ".tmp", ".pid", ".lock", ".png", ".jpg", ".jpeg", ".gif",
                       ".webp", ".pdf", ".mp4", ".mov", ".db", ".sqlite")
_BINARY_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".mp4", ".mov",
                    ".zip", ".tar", ".gz", ".db", ".sqlite", ".woff", ".woff2", ".ttf")


def _is_binary_path(path: str) -> bool:
    return str(path or "").replace("\\", "/").casefold().endswith(_BINARY_SUFFIXES)


def _is_transient_path(path: str) -> bool:
    """A scratch/output path, not the source/config/script change of a turn.

    Shell redirects to /tmp logs and screenshots (and helper scripts staged
    there) are how a turn runs or observes its work, not the checkable change
    itself: the 92-package labels mark such replies 0 (11-28 attribution).
    """
    low = str(path or "").replace("\\", "/").casefold()
    return any(marker in low for marker in _TRANSIENT_DIRS) or low.endswith(_TRANSIENT_SUFFIXES)


_COMMENT_LINE = re.compile(r"^\s*(?:#|//|/\*|\*|<!--|--|;|REM\b|rem\b)")


def _comment_only(text: str) -> bool:
    """True when every non-blank added line is a comment."""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    return all(_COMMENT_LINE.match(line) for line in lines)


_NEWH_TRACE_PREFIXES = (
    ("newh-zcode-", "ZCode"), ("newh-dsh-", "DeepSeek Harness"),
    ("newh-workbuddy-", "WorkBuddy"), ("newh-mimo-", "MiMo Code"),
)

# A live source may state its host explicitly instead of relying on a trace
# prefix or a family the dialect cannot express (``claude-dsh`` still reads as
# "claude").  Only the DSH live adapter mints this key today; historical
# graphs never carry it and keep the original inference below.
_LIVE_HOST_KEY = "rq4_live_host"
_LIVE_HOST_DSH = "dsh"


def _newh_harness_of_trace(trace_id: str) -> str | None:
    for prefix, harness in _NEWH_TRACE_PREFIXES:
        if str(trace_id or "").startswith(prefix):
            return harness
    return None


def _is_newh_node(node) -> bool:
    keys = _keys(node)
    return bool(_newh_harness_of_trace(str(keys.get("trace_id") or keys.get("call_id") or "")))


def _visible_text(node) -> str:
    keys = _keys(node)
    text = keys.get("visible_text")
    if isinstance(text, str):
        return text
    return node.what or ""


def _prompt_text(node) -> str:
    text = node.what or ""
    prefix = "prompt: "
    return text[len(prefix):] if text.startswith(prefix) else text


def _result_text(node) -> str:
    what = node.what or ""
    prefix = "tool result: "
    body = what[len(prefix):] if what.startswith(prefix) else what
    return result_envelope_output(body)


def _is_write(node) -> bool:
    keys = _keys(node)
    if node.kind != "tool_execution":
        return False
    if keys.get("evidence_change") == "files":
        return True
    if str(keys.get("operation") or "") in {
        "file_write", "file_edit", "patch", "notebook_edit", "file_delete",
    }:
        return True
    # plan 2.2 F.6 / F.2: a file written through a command counts as a write.
    return _is_shell_write(node)


_READ_OBSERVATIONS = {"file_read"}


class _GraphView:
    """Read-only lookups built once per graph."""

    def __init__(self, graph, harness: str | None = None) -> None:
        self.graph = graph
        self.nodes = sorted(graph.nodes.values(), key=lambda node: (node.when_start, node.node_id))
        self.position = {node.node_id: index for index, node in enumerate(self.nodes)}
        self.by_kind: dict[str, list] = defaultdict(list)
        for node in self.nodes:
            self.by_kind[node.kind].append(node)
        self.results_by_call: dict[str, list] = defaultdict(list)
        for node in self.nodes:
            if node.kind == "tool_result":
                call_id = _keys(node).get("call_id")
                if call_id:
                    self.results_by_call[str(call_id)].append(node)
        # spec-edge adjacency (coaccess / consume / contains / feedback)
        self.spec_out: dict[str, list] = defaultdict(list)
        self.spec_in: dict[str, list] = defaultdict(list)
        for edge in graph.spec_edges:
            self.spec_out[edge.source_node_id].append(edge)
            self.spec_in[edge.target_node_id].append(edge)
        # trigger adjacency
        self.trigger_out: dict[str, list] = defaultdict(list)
        for edge in graph.edges.values():
            if edge.edge_type == "trigger":
                self.trigger_out[edge.source_node_id].append(edge)
        self.prompts = [node for node in self.nodes if self.is_human_prompt(node)]
        self.harness = harness or self._infer_harness()
        self._turn = self._turn_map()

    # -- identity -----------------------------------------------------------

    @staticmethod
    def is_human_prompt(node) -> bool:
        if node.kind != "prompt":
            return False
        keys = _keys(node)
        if keys.get("intent_source") == "user_prompt":
            return True
        return str(keys.get("origin") or "").casefold() == "human" and str(
            keys.get("role") or "user").casefold() == "user"

    @staticmethod
    def is_agent_message(node) -> bool:
        return node.kind == "llm_decision"

    def unit(self, node) -> str | None:
        keys = _keys(node)
        if node.kind in ("tool_execution", "tool_result"):
            return str(keys["call_id"]) if keys.get("call_id") else None
        if node.kind == "llm_decision":
            return str(keys["agent_message_unit"]) if keys.get("agent_message_unit") else None
        return None

    def results(self, node) -> list:
        call_id = _keys(node).get("call_id")
        return self.results_by_call.get(str(call_id), []) if call_id else []

    def result_text(self, node) -> str | None:
        cache = getattr(self, "_result_text_cache", None)
        if cache is None:
            cache = {}
            self._result_text_cache = cache
        if node.node_id in cache:
            return cache[node.node_id]
        results = self.results(node)
        if not results:
            text = None
        else:
            texts = [_result_text(result) for result in results]
            text = None if any(item is None for item in texts) else "\n".join(texts)
        cache[node.node_id] = text
        return text

    def call_success(self, node) -> bool:
        """The call's own status, falling back to its result statuses."""
        status = str(_keys(node).get("call_status") or "")
        if status:
            return status.casefold() in {"success", "succeeded", "ok", "completed"}
        results = self.results(node)
        return bool(results) and all(result.status == "completed" for result in results)

    def executions(self) -> list:
        return self.by_kind["tool_execution"]

    def messages(self) -> list:
        return self.by_kind["llm_decision"]

    # -- turns --------------------------------------------------------------

    def _turn_map(self) -> dict[str, str]:
        turn: dict[str, str] = {}
        for edge in self.graph.spec_edges:
            if edge.edge_type == "contains" and edge.subkind == "turn":
                turn.setdefault(edge.target_node_id, edge.source_node_id)
        # A sub-agent trace has no human message: its first client/teammate
        # prompt is the task handoff and works as the turn boundary.  A trace
        # with human messages keeps only those (task notifications do not start
        # a user turn).
        boundaries = [node for node in self.nodes
                      if node.kind == "prompt" and self.is_human_prompt(node)]
        if not boundaries:
            boundaries = [node for node in self.nodes if node.kind == "prompt"]
        boundary_ids = {node.node_id for node in boundaries}
        current: str | None = None
        for node in self.nodes:
            if node.node_id in boundary_ids:
                current = node.node_id
                turn.setdefault(node.node_id, node.node_id)
                continue
            if node.node_id not in turn and current is not None:
                turn[node.node_id] = current
        return turn

    def turn_of(self, node) -> str | None:
        return self._turn.get(node.node_id)

    def turn_nodes(self, prompt_id: str) -> list:
        cache = getattr(self, "_turn_nodes_cache", None)
        if cache is None:
            cache = {}
            self._turn_nodes_cache = cache
        if prompt_id not in cache:
            cache[prompt_id] = [node for node in self.nodes
                                if self._turn.get(node.node_id) == prompt_id]
        return cache[prompt_id]

    # -- harness ------------------------------------------------------------

    def _infer_harness(self) -> str:
        live_hosts = [
            str(_keys(node).get(_LIVE_HOST_KEY) or "").strip().casefold()
            for node in self.executions()
        ]
        if any(live_hosts):
            # The fact is trusted only when every execution carries the same
            # non-empty value.  A missing value or two different hosts is an
            # explicit conflict, not a guess in either direction.
            if len(set(live_hosts)) == 1 and live_hosts[0] == _LIVE_HOST_DSH:
                return "DeepSeek Harness"
            return "unknown"
        trace_ids = {str(_keys(node).get("trace_id") or "") for node in self.executions()}
        for trace_id in trace_ids:
            harness = _newh_harness_of_trace(trace_id)
            if harness:
                return harness
        # ``source_family`` separates Claude Code and Codex even when both
        # render their shell tool as "Bash"; Cursor and Copilot share the
        # specstory export, so their tool names decide.  Antigravity, OpenCode
        # and Pi are their own harnesses (they also render tools as
        # bash/read/edit/write, so the name heuristic used to call them
        # Claude Code and applied the wrong dedicated-tool table).
        families = {str(_keys(node).get("source_family") or "").casefold()
                    for node in self.executions()}
        if "codex" in families:
            return "Codex"
        if "claude" in families:
            return "Claude Code"
        if "antigravity" in families:
            return "Antigravity"
        if "opencode" in families:
            return "OpenCode"
        if "pi" in families:
            return "Pi"
        if "copilot_cli" in families:
            return "GitHub Copilot"
        names = {str(_keys(node).get("tool_name") or "").casefold() for node in self.executions()}
        # The normalised tool name collapses Copilot's camelCase tools to
        # read_file/write, so the raw call record is needed to tell a Copilot
        # or Cursor trace from a Claude Code one (11-28: 24 of the 133
        # nolabel traces were misread as Claude Code this way).
        raw_names = {str(_keys(node).get("raw_tool_name") or "").casefold()
                     for node in self.executions()}
        all_names = names | raw_names
        if any(name.startswith(("copilot_", "vscode_")) for name in all_names) or all_names & {
            "texteditgroup", "runtests", "vscode_askquestions", "manage_todo_list",
        }:
            return "GitHub Copilot"
        if all_names & {
            "read_file_v2", "edit_file_v2", "run_terminal_cmd", "run_terminal_command_v2",
            "search_replace", "ripgrep_raw_search", "glob_file_search", "todo_write", "read_lints",
            "read_file", "list_dir", "delete_file", "read_multiple_files", "apply_patch",
        }:
            return "Cursor"
        return "Claude Code" if all_names & {"read", "bash", "edit", "write"} else "unknown"


# R1 static harness tool table (2.1 section 3 F.4 condition 2).  Each entry is
# the product's official tool snapshot in f4-facts-1201/口径对比-工具附表.tsv,
# with the client-side alias spellings recorded in the normalisation registry.
# The table declares an operation's availability, not that the session showed
# the tool: F.4 is judged from this static declaration for every harness,
# Antigravity included (f4-labels-1201).
_DEDICATED_TOOLS: dict[str, dict[str, frozenset[str]]] = {
    "Claude Code": {
        "read": frozenset({"read", "notebookread", "read_file", "readfile"}),
        "search": frozenset({"grep", "glob", "ls", "listdir", "grep_search"}),
        "write": frozenset({"edit", "write", "multiedit", "notebookedit", "delete",
                            "write_to_file"}),
    },
    # Codex reads and searches only through the shell; it has apply_patch to write.
    "Codex": {"read": frozenset(), "search": frozenset(), "write": frozenset({"apply_patch"})},
    "Cursor": {
        "read": frozenset({"read", "read_file", "read_file_v2", "readfile",
                           "read_multiple_files", "view_file"}),
        "search": frozenset({"grep", "rg", "ls", "ripgrep_raw_search", "glob_file_search",
                             "codebase_search", "list_dir", "file_search", "grep_search",
                             "find_file", "search_directory"}),
        "write": frozenset({"edit_file", "edit_file_v2", "search_replace", "apply_patch", "write",
                            "delete_file", "multi_edit", "strreplace", "delete",
                            "write_to_file", "replace_file_content",
                            "multi_replace_file_content"}),
    },
    "GitHub Copilot": {
        "read": frozenset({"view", "read_file", "copilot_readfile", "get_document_content"}),
        "search": frozenset({"glob", "grep", "rg", "grep_search", "file_search", "list_dir",
                             "copilot_findtextinfiles", "semantic_search",
                             "copilot_listdirectory", "find_files"}),
        "write": frozenset({"create", "edit", "str_replace", "create_file", "copilot_createfile",
                            "copilot_replacestring", "texteditgroup", "apply_patch",
                            "copilot_applypatch", "copilot_multireplacestring",
                            "create_directory", "delete_file", "edit_notebook_file",
                            "insert_edit_into_file", "multi_replace_string_in_file",
                            "replace_string_in_file"}),
    },
    # OpenCode and Pi use read/edit/write/grep tools with the same canonical
    # names; the static table keeps their F.4 positives (the 92-package labels
    # mark shell reads/writes/searches 1 in 154/201 OpenCode units and 75/98 Pi
    # units; per-session presence would drop 87 true positives -- 11-28).
    "OpenCode": {
        "read": frozenset({"read"}),
        "search": frozenset({"grep", "glob"}),
        "write": frozenset({"edit", "write", "apply_patch", "patch"}),
    },
    "Pi": {
        "read": frozenset({"read"}),
        "search": frozenset({"find", "grep", "ls", "fffind", "ffgrep"}),
        "write": frozenset({"edit", "write"}),
    },
    # Antigravity becomes a normal static harness: the official snapshot lists
    # view_file / find_file / list_directory / search_directory /
    # create_file / edit_file, so the context window no longer narrows it.
    "Antigravity": {
        "read": frozenset({"view_file", "read_file", "read"}),
        "search": frozenset({"find_file", "list_directory", "search_directory",
                             "grep_search"}),
        "write": frozenset({"create_file", "edit_file", "write_file", "write_to_file",
                            "replace_file_content", "multi_replace_file_content",
                            "write", "edit"}),
    },
    "ZCode": {
        "read": frozenset({"read", "read_file", "readsessioncontext", "str_replace_editor"}),
        "search": frozenset({"grep", "glob", "search_content", "session_search", "session_event_search"}),
        "write": frozenset({"edit", "write", "str_replace_editor", "replace_in_file", "write_to_file"}),
    },
    "DeepSeek Harness": {
        "read": frozenset({"read", "read_file", "readsessioncontext", "str_replace_editor"}),
        "search": frozenset({"grep", "glob", "search_content", "session_search", "session_event_search"}),
        "write": frozenset({"edit", "write", "str_replace_editor", "replace_in_file", "write_to_file"}),
    },
    "WorkBuddy": {
        "read": frozenset({"read", "read_file", "notebookread", "readsessioncontext",
                           "str_replace_editor"}),
        "search": frozenset({"grep", "glob", "search_content", "session_search", "session_event_search"}),
        "write": frozenset({"edit", "multiedit", "notebookedit", "write", "str_replace_editor",
                            "replace_in_file", "write_to_file"}),
    },
    "MiMo Code": {
        "read": frozenset({"read", "read_file", "readsessioncontext", "str_replace_editor"}),
        "search": frozenset({"grep", "glob", "search_content", "session_search", "session_event_search"}),
        "write": frozenset({"edit", "write", "apply_patch", "str_replace_editor",
                            "replace_in_file", "write_to_file"}),
    },
    # SpecStory is an exporter; its official snapshot declares no tool operation
    # of its own (R1 counts only confirmed capability).  Kept empty, as before.
    "SpecStory": {},
}

# No harness is judged from the tools its session happens to show any more.
_HARNESS_DYNAMIC: dict[str, dict[str, frozenset[str]]] = {}


_DISPATCH_NEW = frozenset({"agent", "task", "spawn_agent", "spawn_subagent", "subagent",
                           "runsubagent", "run_subagent"})
_DISPATCH_FOLLOWUP = frozenset({"followup_task", "send_input", "resume_agent", "task_followup"})


_ASK_TOOLS = frozenset({"askuserquestion", "ask_user", "ask_question", "question",
                        "request_user_input", "request_user_input_async", "vscode_askquestions",
                        "ask_user_question", "ask_me"})


_DEF_PATTERNS = (
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?def\s+([A-Za-z_]\w{2,})"),
    re.compile(r"^\s*(?:export\s+|default\s+)*class\s+([A-Za-z_]\w{2,})"),
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w{2,})"),
    re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w{2,})"),
    re.compile(r"^\s*(?:export\s+)?(?:interface|struct|enum|trait|type)\s+([A-Za-z_]\w{2,})"),
    re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w{2,})\s*=\s*"
               r"(?:async\s*)?(?:\([^)]*\)\s*=>|function\b|\()"),
    re.compile(r"^\s*(?:public|private|protected|internal|static|final|abstract|sealed|open|"
               r"partial|data|export|default|async|suspend|\s)*\s*(?:class|interface|enum|record)\s+"
               r"([A-Za-z_]\w{2,})"),
)


def _defined_symbols(text: str, *, patch: bool = False) -> list[str]:
    """Function/class/type definitions a write *adds*.

    In patch mode only ``+`` lines are new code: context and removed lines
    merely repeat what the file already had, so they must not become symbols.
    """
    symbols: list[str] = []
    for line in (text or "").splitlines():
        if patch:
            if line.startswith("+++") or line.startswith(("---", "@@", "***", "diff ")):
                continue
            if not line.startswith("+"):
                continue
            candidate = line[1:]
        else:
            candidate = line
        for pattern in _DEF_PATTERNS:
            match = pattern.match(candidate)
            if match:
                name = match.group(1)
                if name not in symbols:
                    symbols.append(name)
                break
    return symbols


def _detail_text(node) -> str:
    """``action_detail`` as plain text (a JSON-string patch body decoded).

    fix1125-b normalises a lone ``apply_patch`` heredoc into a patch call whose
    parameters are the patch body itself; the builder then stores that body as
    a JSON string (a quoted JSON scalar) instead of a JSON object.  Decode that
    form so patch lines are real lines again.  A plain ``action_detail`` is
    returned unchanged.  merge-ineff-1126.
    """
    detail = _keys(node).get("action_detail")
    if not isinstance(detail, str) or not detail:
        return ""
    parsed = _json_value(detail, None)
    if isinstance(parsed, str) and parsed.strip():
        return parsed
    return detail


def _write_text(node) -> str:
    """The text a write adds (new content, new_string, or added patch lines)."""
    params = _params(node)
    parts: list[str] = []
    for key in ("content", "new_string", "new_str", "newString", "new_text", "code",
                "replacementcontent", "replacement_content", "ReplacementContent"):
        value = params.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    edits = params.get("edits")
    if isinstance(edits, list):
        for edit in edits:
            if isinstance(edit, dict) and isinstance(edit.get("new_string"), str):
                parts.append(edit["new_string"])
    chunks = params.get("ReplacementChunks")
    if isinstance(chunks, list):
        for chunk in chunks:
            if isinstance(chunk, dict):
                value = chunk.get("ReplacementContent") or chunk.get("replacement_content")
                if isinstance(value, str) and value:
                    parts.append(value)
    if _is_newh_node(node):
        value = params.get("file_text")
        if isinstance(value, str) and value:
            parts.append(value)
    # Patch bodies (Codex apply_patch, Cursor apply_patch) arrive as the raw
    # argument text in ``action_detail`` or in structural parameters.
    for key in ("patch", "input", "diff"):
        value = params.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    detail = _detail_text(node)
    if detail and detail not in parts and (
        "*** Begin Patch" in detail or detail.lstrip().startswith(("---", "+++", "diff "))
    ):
        parts.append(detail)
    parts.append(_command_write_text(node))
    return "\n".join(part for part in parts if part)


_REFERENCE_WORDS = re.compile(r"\b(?:deprecated|legacy|obsolete|broken|unused|do not use|"
                              r"don't use|not (?:work|used)|不再使用|已废弃|废弃)\b", re.I)


_USER_ASKS_NEW = re.compile(
    r"\b(?:new file|create (?:a )?new|add (?:a )?new|write (?:a )?new|rewrite|replace|"
    r"from scratch|start over)\b|新建|重写|替换|另起", re.I)


def _user_asks_new(view: _GraphView, node) -> bool:
    position = view.position[node.node_id]
    for prompt in reversed(view.prompts):
        if view.position[prompt.node_id] >= position:
            continue
        return bool(_USER_ASKS_NEW.search(_prompt_text(prompt)))
    return False


def _near_name(name: str, other: str) -> bool:
    left, right = name.casefold().replace("_", "").replace("-", ""), other.casefold().replace("_", "").replace("-", "")
    if left == right:
        return True
    if min(len(left), len(right)) < 5:
        return False
    if left in right or right in left:
        return True
    return SequenceMatcher(None, left, right).ratio() >= 0.9


def _symbol_defined_in(text: str, symbol: str) -> bool:
    patch = "*** Begin Patch" in text or str(text).lstrip().startswith(("--- ", "diff "))
    return any(_near_name(symbol, name) for name in _defined_symbols(text, patch=patch))


_LINE_HIT = re.compile(
    r"([A-Za-z]:[\\/][^\s:\"'<>|]+\.\w{1,8}|[^\s:\"'<>|]+\.\w{1,8}):(\d+)(?::\d+)?")


_USER_LINE = re.compile(r"(?:\bline[s]?\s+(\d+)|第\s*(\d+)\s*行|\bL(\d+)\b|:(\d+)\b)", re.I)


def _is_search_command(node) -> bool:
    command = _command(node)
    if not command:
        return False
    try:
        return any(_classify_stage(stage, piped) == "search"
                   for stage, piped in _stage_groups(command))
    except Exception:  # pragma: no cover - malformed command text
        return False


def _line_count(text: str | None) -> int | None:
    if text is None:
        return None
    return len(text.splitlines())


def _requested_range(node) -> tuple[int, int | None] | None:
    params = _params(node)
    for start_key, end_key in (("offset", "limit"), ("start_line", "end_line"),
                               ("startLine", "endLine")):
        start = params.get(start_key)
        if isinstance(start, int):
            if start_key.endswith("limit") and end_key in params and isinstance(params[end_key], int):
                return start, start + params[end_key] - 1
            return start, params.get(end_key) if isinstance(params.get(end_key), int) else None
    view_range = params.get("view_range")
    if isinstance(view_range, list) and len(view_range) == 2 and all(isinstance(v, int) for v in view_range):
        return view_range[0], view_range[1]
    return None


def _range_covers(big: tuple[int, int | None], small: tuple[int, int | None]) -> bool:
    start, end = small
    if big[0] > start:
        return False
    return big[1] is None or (end is not None and end <= big[1])


def _range_overlaps(left: tuple[int, int | None], right: tuple[int, int | None]) -> bool:
    left_end = left[1] if left[1] is not None else 10**9
    right_end = right[1] if right[1] is not None else 10**9
    return left[0] <= right_end and right[0] <= left_end


def _added_text(node) -> str:
    text = _write_text(node)
    if "*** Begin Patch" in text or text.lstrip().startswith(("--- ", "diff ")):
        return "\n".join(line[1:] for line in text.splitlines()
                         if line.startswith("+") and not line.startswith("+++"))
    return text


def _removed_text(node) -> str:
    params = _params(node)
    for key in ("old_string", "old_str", "oldString", "old_text", "old_content",
                "TargetContent", "target_content", "targetcontent"):
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    text = _write_text(node)
    if "*** Begin Patch" in text:
        return "\n".join(line[1:] for line in text.splitlines()
                         if line.startswith("-") and not line.startswith("---"))
    return ""


_READ_HEADS = frozenset({"cat", "bat", "batcat", "nl", "tac", "head", "tail", "less", "more",
                         "sed", "awk", "get-content", "gc", "type", "get-childitem"})


_SEARCH_HEADS = frozenset({"grep", "egrep", "fgrep", "rg", "ag", "ack", "find", "fd", "select-string",
                           "sls", "get-childitem"})


_WRITE_REDIRECT = re.compile(r"(?:^|[^0-9&>])>{1,2}\s*[^\s&|;]+")


_SHELL_WRITE = re.compile(
    r"\b(?:sed\s+-[a-zA-Z]*i|perl\s+-[a-zA-Z]*i|tee|set-content|out-file|add-content|apply_patch|"
    r"cat\s*>|python[0-9.]*\s+-c[^\n]*open\([^)\n]*['\"](?:w|a)|node\s+-e[^\n]*writefilesync)",
    re.I,
)


def _shell_tokens(command: str) -> list[str]:
    """Words and control operators of a shell line, quote-aware.

    ``shell_words._segments`` returns None for some records (``$?``, unicode
    patterns); the old fallback split on every ``|`` even inside quotes, so
    ``rg "Tests|×" file`` lost its file operand (11-28 F.4 TP analysis).
    """
    tokens: list[str] = []
    word: list[str] = []
    quote = None
    index = 0

    def flush():
        if word:
            tokens.append("".join(word))
            word.clear()

    while index < len(command):
        char = command[index]
        if quote is not None:
            if char == quote:
                quote = None
            else:
                word.append(char)
            index += 1
            continue
        if char in ("'", '"'):
            quote = char
            index += 1
            continue
        if char in "&|;":
            flush()
            two = command[index:index + 2]
            if two in ("&&", "||"):
                tokens.append(two)
                index += 2
            else:
                tokens.append(char)
                index += 1
            continue
        if char in " \t\r\n":
            flush()
            index += 1
            continue
        word.append(char)
        index += 1
    flush()
    return tokens


def _stage_groups(command: str) -> list[tuple[list[str], bool]]:
    """Every simple command in *command*, with whether it reads a pipeline's stdin.

    Split on ``&&``, ``;``, ``||`` and ``|`` (plan 2.2 F.4).  A stage after a
    pipe consumes stdin, so ``git remote -v | head -2`` is not a file read:
    only a stage with its own file operand can be done by a dedicated tool.
    """
    segments = _segments(command, sequences=True)
    if segments is not None:
        return [(stage, index > 0) for segment in segments for index, stage in enumerate(segment)]
    groups: list[tuple[list[str], bool]] = []
    current: list[str] = []
    piped = False
    for token in _shell_tokens(command):
        if token in ("&&", "||", ";"):
            if current:
                groups.append((current, piped))
            current, piped = [], False
        elif token == "|":
            if current:
                groups.append((current, piped))
            current, piped = [], True
        else:
            current.append(token)
    if current:
        groups.append((current, piped))
    return groups


def _stages(command: str) -> list[list[str]]:
    """Every simple command in *command*, split on ``&&``, ``;``, ``||`` and ``|``."""
    return [stage for stage, _piped in _stage_groups(command)]


def _head_word(stage: list[str]) -> str:
    index = 0
    while index < len(stage):
        word = stage[index]
        if re.match(r"^[A-Za-z_][\w]*=", word) or word in {"sudo", "time", "command", "builtin",
                                                            "env", "nohup", "xargs"}:
            index += 1
            continue
        if word in {"timeout"} and index + 1 < len(stage):
            index += 2
            continue
        break
    return _basename(stage[index]).casefold() if index < len(stage) else ""


_SHELL_PUNCT = frozenset({")", "(", "{", "}", ";", "&&", "||", "|", "then", "do", "done",
                          "fi", "esac", ";;", "&"})


def _operands(stage: list[str]) -> list[str]:
    """Words after the command head that are neither options nor redirections."""
    head = _head_word(stage)
    try:
        start = stage.index(head)
    except ValueError:
        start = 0
    operands = []
    skip = False
    for word in stage[start + 1:]:
        if skip:
            skip = False
            continue
        if word in {">", ">>", "<", "2>", "2>>", "|"}:
            skip = True
            continue
        if word.startswith(("-", ">", "<")):
            continue
        if word in _SHELL_PUNCT:
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", word) and "/" not in word and "." not in word:
            continue
        if re.match(r"^\d+$", word):
            continue
        operands.append(word)
    return operands


_READ_FIRST = frozenset({"cat", "bat", "batcat", "nl", "tac", "head", "tail", "less", "more",
                         "get-content", "gc", "type"})


_READ_RANGED = frozenset({"sed", "awk"})


_GREP_OPTION_VALUE = frozenset({"-A", "-B", "-C", "-m", "--max-count", "--context",
                                "--after-context", "--before-context", "-e", "--regexp",
                                "-f", "--file", "-g", "--glob", "--iglob", "-t", "--type",
                                "-T", "--type-not", "-d", "--max-depth", "--max-filesize",
                                "--replace", "--sort", "--threads", "-j"})


def _input_redirects(stage: list[str]) -> list[str]:
    """Targets of ``< file`` input redirections (not heredoc ``<<``)."""
    out = []
    for index, word in enumerate(stage[:-1]):
        if word == "<":
            target = stage[index + 1]
            if target not in {"&", "-"}:
                out.append(target)
    return out


def _grep_positionals(stage: list[str]) -> list[str]:
    """Non-option grep words, keeping numeric patterns.

    ``_operands`` drops every digit (it is guarding file-descriptor numbers),
    which made ``grep -n "253" file`` look like a lone pattern with no file
    (f4-labels-1201 nexus m13624/m30003/m32475/m32477).  Parse grep's own
    options here so a numeric pattern and its file both survive.
    """
    positional = []
    skip = False
    after_dashdash = False
    for word in stage[1:]:
        if skip:
            skip = False
            continue
        if after_dashdash:
            positional.append(word)
            continue
        if word == "--":
            after_dashdash = True
            continue
        if word in {">", ">>", "<", "2>", "2>>", "|"}:
            skip = True
            continue
        if word.startswith("-"):
            if word in _GREP_OPTION_VALUE:
                skip = True
            continue
        positional.append(word)
    return positional


def _grep_file_operands(stage: list[str]) -> list[str]:
    positional = _grep_positionals(stage)
    explicit = any(word in {"-e", "--regexp"} for word in stage)
    return positional if explicit else positional[1:]


def _classify_stage(stage: list[str], piped: bool = False) -> str | None:
    # A subshell ``( ... )`` is not segmented by _segments; the words around
    # the parentheses are not reliable operands (``tail -2 ) ( cd X``).
    if any(word in {")", "("} for word in stage):
        return None
    head = _head_word(stage)
    operands = _operands(stage)
    if head in _READ_FIRST or head == "wc":
        if not operands:
            # ``wc -l < file`` and ``head < file`` read a named file through
            # an input redirect; the dedicated Read tool can do that
            # (f4-labels-1201 zaebee m0121).
            return "read" if _input_redirects(stage) else None
        if piped and not any("/" in word or "." in word for word in operands):
            return None  # ``... | tail -2``: stdin, no file of its own
        return "read"
    if head in _READ_RANGED:
        if head == "sed":
            scripted = any(word.startswith("-n") or word.startswith("-e") for word in stage)
            if not scripted:
                return None
            # A sed/awk stage needs its own file operand; otherwise it reads stdin.
            return "read" if len(operands) >= 2 else None
        if head == "awk":
            if not any("print" in word for word in stage):
                return None
            return "read" if len(operands) >= 2 else None
    if head in _SEARCH_HEADS:
        if head == "find":
            return "search" if operands else None
        if head == "get-childitem":
            return "search"
        if head in {"grep", "egrep", "fgrep"}:
            # grep needs a pattern and a path; a lone grep reads stdin.  The
            # pattern may be numeric, so use grep's own positional parse.
            return "search" if _grep_file_operands(stage) else None
        if piped and len(operands) < 2:
            return None  # pattern only, searches stdin
        return "search"
    if head == "ls":
        # ``ls`` with a glob operand lists files the dedicated
        # ls/listdir/glob tools list (OpenCode's static table includes ls;
        # 11-29 extra: watermarkhu m0246 ``ls crates/*.rs > /tmp/x`` labelled
        # F.4 was lost when ls was left unclassified).  An ``ls`` that only
        # verifies a produced path — ``ls dir/``, ``ls $TMPDIR/…``,
        # ``ls -a .markdownlint*`` after a curl/tar/cp step — was not
        # labelled F.4 (binhex m0095, fogodev m0409, orin-dx m0382/m0388,
        # m0455): keep search only for a bare glob with no ``-`` options.
        if any(word.startswith("-") for word in operands):
            return None
        return ("search" if any("*" in word or "?" in word for word in operands)
                else None)
    if head == "git" and "git" in stage:
        index = stage.index("git")
        if len(stage) > index + 1 and stage[index + 1] == "grep":
            return "search"
    return None


def _command_writes(command: str | None) -> bool:
    """Whether a shell command writes a file (redirect, tee, in-place edit, patch)."""
    if not isinstance(command, str) or not command:
        return False
    if _shell_write_targets(command):
        return True
    for stage, _piped in _stage_groups(command):
        head = _head_word(stage)
        if head in {"apply_patch", "tee", "set-content", "out-file", "add-content", "new-item"}:
            return True
        if head == "sed" and any(re.match(r"-[a-zA-Z]*i", word) for word in stage[1:]):
            return True
        if head in {"python", "python3", "py"} and any(
                re.search(r"open\([^)\n]*['\"][wa]", word) for word in stage):
            return True
        if head == "node" and any("writefilesync" in word.casefold() for word in stage):
            return True
    return False


def _user_mentions(view: _GraphView, node, programs: list[str]) -> bool:
    """Whether the user's own request in this turn named one of the programs."""
    if not programs:
        return False
    position = view.position[node.node_id]
    for prompt in reversed(view.prompts):
        if view.position[prompt.node_id] >= position:
            continue
        text = _prompt_text(prompt).casefold()
        return any(re.search(rf"(?<![\w-]){re.escape(program)}(?![\w-])", text)
                   for program in programs)
    return False


_DEDICATED_REFUSAL = re.compile(
    r"(?:"
    r"(?:not allowed|permission denied|denied|rejected|refused)\s+(?:to\s+)?"
    r"(?:use|using|use of)?\s*(?:the\s+)?(?:tool\s+)?"
    r"(?:apply_patch|read|write|edit|grep|glob|bash|shell)\b"
    r"|(?:the\s+)?(?:apply_patch|read|write|edit|grep|glob|bash|shell)\s+tool\s+(?:is\s+)?"
    r"(?:not allowed|not permitted|denied|rejected|refused|unavailable)"
    r"|(?:user|they)\s+(?:rejected|denied|refused)\s+(?:the\s+)?(?:use of\s+)?"
    r"(?:the\s+)?(?:tool|apply_patch|read|write|edit|grep)"
    r")", re.I)


def _rejected_tool_feedback(view: _GraphView, node) -> bool:
    """The user refused a dedicated tool and the agent then used the shell (E.2).

    A sandbox or execution error is not a refusal of the dedicated tool; only
    text that names a tool within one sentence of the refusal counts.
    """
    for edge in view.spec_in.get(node.node_id, ()):
        if edge.edge_type != "feedback":
            continue
        source = view.graph.nodes.get(edge.source_node_id)
        if source is None:
            continue
        text = _result_text(source) or source.what or ""
        if _DEDICATED_REFUSAL.search(text):
            return True
    return False


_VALUE_WORD = re.compile(r"""[^\s"'`<>()\[\]{},;=]+""")


_TRAILING = "\"'`)]}】」』”’.,;:!。，；：！"


_NOT_QUESTION_END = re.compile(r"[?？]")


def _value_words(text: str) -> set[str]:
    found: set[str] = set()
    for word in _VALUE_WORD.findall(text or ""):
        # Trailing sentence punctuation is not punctuation *in* the value:
        # "components." / "changes." / "manifest." are ordinary words, not
        # concrete values (11-29 F.5 FP analysis).  A real path keeps its
        # internal "./-_:" characters.
        word = word.strip(_TRAILING)
        if len(word) >= 8 and any(character in "/\\._:-" or character.isdigit() for character in word):
            found.add(word)
    return found


def _last_paragraph(text: str) -> str:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]
    return blocks[-1] if blocks else ""


def _is_question_paragraph(text: str) -> bool:
    paragraph = _last_paragraph(text)
    if not paragraph:
        return False
    # plan 2.2 / section 7: the last paragraph contains a question; a question
    # mark may be followed by quotes or brackets, so never test the last char.
    return bool(_NOT_QUESTION_END.search(paragraph))


def _next_message_unit(view: _GraphView, node):
    """The next record after *node* that can end its turn.

    plan 2.2 F.5 requires the user's message to come 紧接着: a tool call in
    between is not the user answering, so it is returned as the next record
    (and the caller rejects it).  Several text nodes of the same Agent message
    are not records of their own.
    """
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


_NOT_VERIFIED = re.compile(
    r"(?:not\s+(?:yet\s+)?(?:verified|tested|checked)|haven['’]?t\s+(?:verified|tested|run|checked)|"
    r"didn['’]?t\s+(?:verify|test|run|check)|untested|请(?:您|你)?(?:自行)?(?:验证|测试|确认)|"
    r"未(?:能)?(?:验证|测试)|没有(?:运行|测试|验证)|无法(?:在这里|在当前环境)?(?:验证|测试)|"
    r"you\s+(?:should|can|may)\s+(?:run|test|verify|check)|"
    r"протестир|проверь(?:те)?|перезагруз|перевір(?:те)?|спробуй(?:те)?)", re.I)


_RUN_HEADS = frozenset({"node", "python", "python3", "py", "go", "cargo", "make", "dotnet", "java",
                        "ruby", "php", "deno", "bun", "npx", "npm", "yarn", "pnpm", "mvn", "gradle"})
