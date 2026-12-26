"""Split one rendered SpecStory tool block into its request and its output (A1).

Status comes only from explicit markers (``<tool_use_error>``, exit codes).

A block reads ``<details><summary>Tool use: **name** • summary</summary> ...``
(older exports drop the ``<details>`` wrapper and start with the header line).
Only what the agent sent counts as the request: the summary, a
``Parameters:`` JSON block, an ``**Input:**`` list, and for a few tools a
leading line or fence. Everything else in the block (``Result:``,
``Additional data:``, ``Status:``, output fences, diffs) is output and never
reaches the call's arguments.

``request_complete`` is true only when the export carries every parameter that
shapes the result (paths with line ranges, search pattern with scope and
options, full command text). An incomplete request still says what the call
may change, but is never compared as "the same request".
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote

_SUMMARY = re.compile(r"<summary>(?P<text>.*?)</summary>", re.DOTALL)
_HEADER = re.compile(r"\A\s*Tool use: \*\*(?P<name>[^*\n]+)\*\*[ \t]*(?P<rest>.*)\Z", re.DOTALL)
_FENCE_OPEN = re.compile(r"^(?P<ticks>`{3,})(?P<lang>[^`]*)$")
_LABELS = {"Parameters:", "Additional data:", "Result:", "**Input:**", "**Result:**",
           "**Output:**", "Input:", "Output:", "Error:"}
_INPUT_ITEM = re.compile(r"^- (?P<key>[\w.$-]+):[ \t]*(?P<value>.*)$")
_BACKTICKED = re.compile(r"\A`(?P<value>[^`]*)`\Z")
_PAIR = re.compile(r"(?P<key>\w+) `(?P<value>[^`]*)`")
_EXIT_LINE = re.compile(r"(?m)^\s*(?:Process exited with code|Exit code:)\s*(-?\d+)\s*$")
_CLAUDE_EXIT = re.compile(r"\A\s*Exit code (-?\d+)\s*(?:\n|\Z)")
_TOOL_ERROR = re.compile(r"<tool_use_error>")
_CODEX_PATCH_HEADING = re.compile(r"^\*\*(?:Update|Add|Delete|Move)[^`]*`(?P<path>[^`]+)`")
_COPILOT_READ = re.compile(
    r"\[\]\((?P<url>file://[^)#\s]+)(?:#[^)]*)?\)(?:,\s*lines\s+(?P<start>\d+)\s+to\s+(?P<end>\d+))?")
_SHELL_LANGS = {"bash", "sh", "shell", "zsh", "powershell", "ps1", "pwsh", "cmd", "console"}

_CLAUDE_EXIT_TOOLS = {"Read", "Bash", "Edit", "Write"}
_CODEX_EXIT_TOOLS = {"exec_command", "write_stdin"}
_CURSOR_READS = {"read_file", "read_file_v2", "copilot_readFile"}
_EDITS = {"search_replace", "edit_file", "edit_file_v2", "write", "create_file", "delete_file",
          "edit_notebook", "replace_string_in_file", "copilot_replaceString",
          "copilot_multiReplaceString", "copilot_createFile", "insert_edit_into_file"}
_TERMINALS = {"run_terminal_cmd", "run_terminal_command_v2", "run_in_terminal"}
_PATH_KEYS = ("file_path", "filePath", "target_file", "targetFile", "relativeWorkspacePath",
              "path", "notebook_path", "target_notebook")
# Cursor's glob block renders the complete query in its summary and the result
# body below it; unlike Grep/Glob no option or line range is dropped.
_GLOB_SEARCH = "glob_file_search"
_COMMAND_PREFIX = re.compile(r"\ARun command:\s*")
_FILE_PREFIX = re.compile(r"\A(?:Read|Edit|Write|Create|Update|Delete) file:\s*")


@dataclass(frozen=True)
class RenderedCall:
    tool_name: str | None
    arguments: dict[str, Any]
    request_complete: bool
    output: str | None
    status: str = "unknown"


@dataclass
class _Item:
    kind: str  # "text", "label" or "fence"
    text: str
    lang: str = ""


@dataclass
class _Parts:
    rest: str
    items: list[_Item]
    params: dict[str, Any] | None = None
    inputs: dict[str, Any] | None = None
    code: str | None = None
    request: set[int] = field(default_factory=set)


def _items(text: str) -> list[_Item]:
    items: list[_Item] = []
    lines = text.split("\n")
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        inline = re.match(r"^(?P<label>Input(?: \(truncated\))?:)\s*(?P<ticks>`{3,})\s*$", stripped)
        opened = _FENCE_OPEN.match(stripped)
        if inline or opened:
            if inline:
                items.append(_Item("label", "Input:"))
            ticks = (inline or opened).group("ticks")
            lang = "" if inline else opened.group("lang").strip()
            body: list[str] = []
            index += 1
            while index < len(lines) and lines[index].rstrip() != ticks:
                body.append(lines[index])
                index += 1
            items.append(_Item("fence", "\n".join(body), lang))
        elif stripped in _LABELS:
            items.append(_Item("label", stripped))
        elif stripped:
            items.append(_Item("text", stripped))
        index += 1
    return items


def _json(text: str) -> Any:
    for candidate in (html.unescape(text), text):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def decode_rendered_arguments(value: Any) -> Any:
    """Unwrap container-valued JSON fields and HTML in rendered commands."""
    if isinstance(value, list):
        return [decode_rendered_arguments(item) for item in value]
    if isinstance(value, dict):
        restored = {}
        for key, item in value.items():
            if key in {"questions", "filePaths"} and isinstance(item, str):
                decoded = _json(item)
                if isinstance(decoded, (dict, list)):
                    item = decoded
            if key in {"command", "cmd"} and isinstance(item, str):
                item = html.unescape(item)
            elif key == "commandLine" and isinstance(item, dict) and isinstance(item.get("original"), str):
                item = {**item, "original": html.unescape(item["original"])}
            restored[key] = decode_rendered_arguments(item)
        return restored
    return value


def resolve_rendered_edit(arguments: dict[str, Any], earlier: list[dict[str, Any]]) -> dict[str, Any]:
    path = arguments.get("file_path")
    if not isinstance(path, str) or "/" in path or "\\" in path:
        return arguments
    paths = set()
    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {*_PATH_KEYS, "file_paths", "filePaths"}:
                    for candidate in item if isinstance(item, list) else [item]:
                        if isinstance(candidate, str) and candidate.replace("\\", "/").rsplit("/", 1)[-1] == path:
                            paths.add(candidate)
                elif isinstance(item, (dict, list)):
                    collect(item)
        elif isinstance(value, list):
            for item in value: collect(item)
    for call in earlier:
        collect(call.get("arguments"))
    full_paths = {candidate for candidate in paths if "/" in candidate or "\\" in candidate}
    return {**arguments, "file_path": next(iter(full_paths))} if len(full_paths) == 1 else arguments


def _split(body: str) -> tuple[str, str, str] | None:
    """(name, summary rest, text after the summary), or None if not a rendered block."""
    summary = _SUMMARY.search(body)
    if summary is not None:
        visible = summary.group("text")
        after = body[summary.end():]
        after = re.sub(r"</details>\s*\Z", "", after.strip())
    else:
        first, _, after = body.strip().partition("\n")
        visible = first
    header = _HEADER.match(visible.strip())
    if header is None:
        return None
    rest = header.group("rest").strip()
    if rest.startswith("•"):
        rest = rest[1:].strip()
    # Later " • " parts are result counts ("**8** results"), not the request.
    rest = rest.split(" • ", 1)[0].strip()
    return header.group("name").strip(), rest, after


def _parse_sections(parts: _Parts) -> None:
    items = parts.items
    for index, item in enumerate(items):
        if item.kind != "label":
            continue
        if item.text == "Parameters:" and index + 1 < len(items) and items[index + 1].kind == "fence":
            value = _json(items[index + 1].text)
            if isinstance(value, dict):
                parts.params = value
                parts.request.update({index, index + 1})
        elif item.text == "Input:" and index + 1 < len(items) and items[index + 1].kind == "fence":
            parts.code = items[index + 1].text
            parts.request.update({index, index + 1})
        elif item.text == "**Input:**":
            inputs: dict[str, Any] = {}
            parts.request.add(index)
            cursor = index + 1
            while cursor < len(items) and items[cursor].kind != "label":
                entry = _INPUT_ITEM.match(items[cursor].text) if items[cursor].kind == "text" else None
                if entry is None:
                    break
                value = entry.group("value").strip()
                parts.request.add(cursor)
                if not value and cursor + 1 < len(items) and items[cursor + 1].kind == "fence":
                    cursor += 1
                    value = items[cursor].text
                    parts.request.add(cursor)
                else:
                    quoted = _BACKTICKED.match(value)
                    value = quoted.group("value") if quoted else value
                inputs[entry.group("key")] = value
                cursor += 1
            parts.inputs = inputs


def _lead(parts: _Parts) -> list[int]:
    """Indices of the text lines before the first label or fence."""
    lead = []
    for index, item in enumerate(parts.items):
        if item.kind != "text":
            break
        lead.append(index)
    return lead


def _first_path(mapping: dict[str, Any] | None) -> str | None:
    if not mapping:
        return None
    for key in _PATH_KEYS:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _file_url_path(url: str) -> str:
    path = unquote(url.removeprefix("file://"))
    return path[1:] if re.match(r"^/[A-Za-z]:", path) else path


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _claude_request(name: str, parts: _Parts) -> tuple[dict[str, Any], bool]:
    lead = _lead(parts)
    arguments: dict[str, Any] = {}
    description: list[str] = []
    # Older exports put the path or command on the header line itself.
    for index in [None, *lead]:
        line = parts.rest if index is None else parts.items[index].text
        if not line:
            continue
        quoted = _BACKTICKED.match(line)
        pairs = dict(_PAIR.findall(line)) if name in {"Grep", "Glob"} else {}
        if pairs:
            arguments.update(pairs)
        elif quoted and name in {"Read", "Edit", "Write"}:
            arguments["file_path"] = quoted.group("value")
        elif quoted and name == "Bash":
            arguments["command"] = quoted.group("value")
        else:
            description.append(line)
        if index is not None:
            parts.request.add(index)
    fences = [index for index, item in enumerate(parts.items) if item.kind == "fence"]
    if name == "Bash" and "command" not in arguments and fences:
        first = parts.items[fences[0]]
        if first.lang.casefold() in _SHELL_LANGS:
            arguments["command"] = first.text
            parts.request.add(fences[0])
    if name == "Write" and fences:
        # The written content comes first; the receipt or error follows it.
        arguments["content"] = parts.items[fences[0]].text
        parts.request.add(fences[0])
    if name == "Task" and description:
        arguments["description"] = "\n".join(description)
    if name == "Bash":
        return arguments, "command" in arguments
    # Read exports drop offset/limit and Grep exports drop options, so the
    # line range and the search are never known in full.
    if name in {"Edit", "Write"}:
        return arguments, "file_path" in arguments
    return arguments, False


def _codex_patch_request(parts: _Parts) -> tuple[dict[str, Any], bool] | None:
    paths: list[str] = []
    for index, item in enumerate(parts.items):
        heading = _CODEX_PATCH_HEADING.match(item.text) if item.kind == "text" else None
        if heading:
            paths.append(heading.group("path"))
            parts.request.add(index)
            if index + 1 < len(parts.items) and parts.items[index + 1].kind == "fence":
                parts.request.add(index + 1)
    if not paths:
        return None
    return {"file_paths": paths}, True


def _request(name: str, parts: _Parts) -> tuple[dict[str, Any], bool]:
    params, inputs, rest = parts.params, parts.inputs, parts.rest
    raw = params if params is not None else inputs
    if name == "textEditGroup":
        match = re.search(r"Edit:\s*\*\*([^*\n]+)\*\*", rest)
        if match:
            ranges = [[int(a), int(b)] for item in parts.items
                      for a, b in re.findall(r"@@ lines (\d+)-(\d+) @@", item.text)]
            return {"file_path": html.unescape(match[1]), "line_ranges": ranges}, False
    if name in {"Read", "Bash", "Edit", "Write", "Grep", "Glob", "Task"}:
        return _claude_request(name, parts)
    if name == "exec_command":
        if inputs:
            return dict(inputs), bool(inputs.get("cmd") or inputs.get("command"))
        quoted = _BACKTICKED.match(rest)
        return ({"cmd": quoted.group("value")}, True) if quoted else ({}, False)
    if name == "exec":
        return ({"code": parts.code}, False) if parts.code is not None else ({}, False)
    if name == "apply_patch":
        if inputs and isinstance(inputs.get("input"), str):
            return {"patch": inputs["input"]}, True
        if params is not None:
            path = _first_path(params)
            return ({"file_path": path}, True) if path else (dict(params), False)
        patch = _codex_patch_request(parts)
        if patch is not None:
            return patch
        return {}, False
    if name in _CURSOR_READS:
        source = raw or {}
        path = _first_path(source)
        start = _int(source.get("offset", source.get("startLine", source.get("start_line_one_indexed"))))
        end = _int(source.get("endLine", source.get("end_line_one_indexed_inclusive")))
        limit = _int(source.get("limit"))
        if name == "copilot_readFile" and path is None:
            match = _COPILOT_READ.search(rest)
            if match:
                path = _file_url_path(match.group("url"))
                if match.group("start"):
                    start, end = int(match.group("start")), int(match.group("end"))
        if path is None and _FILE_PREFIX.match(rest):
            path = _FILE_PREFIX.sub("", rest).strip().strip("`\"'")
        arguments: dict[str, Any] = {"file_path": path} if path and path != "undefined" else {}
        if not arguments:
            return {}, False
        if start is not None and end is not None and end >= start:
            limit = end - start + 1
        if start is not None:
            arguments["offset"] = start
        if limit is not None:
            arguments["limit"] = limit
        # A Parameters block is the whole tool input: no range means the whole file.
        whole_input = params is not None and params.get("should_read_entire_file") is not False and not any(
            key in params for key in (
                "offset", "limit", "startLine", "endLine",
                "start_line_one_indexed", "end_line_one_indexed_inclusive",
            ))
        complete = whole_input or (start is not None and limit is not None)
        if whole_input:
            arguments["whole_file"] = True
        return arguments, complete
    if name in _EDITS:
        source = raw or {}
        replacements = source.get("replacements")
        if isinstance(replacements, list):
            paths = [_first_path(item) for item in replacements if isinstance(item, dict)]
            if paths and all(paths):
                return {"file_paths": list(dict.fromkeys(paths))}, True
        path = _first_path(source)
        if path is None and _FILE_PREFIX.match(rest):
            path = _FILE_PREFIX.sub("", rest).strip().strip("`\"'")
        if path:
            arguments = {key: value for key, value in source.items() if key not in _PATH_KEYS}
            arguments["file_path"] = path
            return arguments, True
        return dict(source), False
    if name in _TERMINALS:
        command = None
        background = False
        if params is not None:
            line = params.get("commandLine")
            command = line.get("original") if isinstance(line, dict) else params.get("command")
            background = params.get("isBackground") is True
        elif inputs:
            command = inputs.get("command")
            background = str(inputs.get("isBackground", "")).casefold() == "true"
        elif _COMMAND_PREFIX.match(rest):
            command = _COMMAND_PREFIX.sub("", rest).strip()
        fences = [index for index, item in enumerate(parts.items) if item.kind == "fence"]
        if command is None and fences and parts.items[fences[0]].lang.casefold() in _SHELL_LANGS:
            command = parts.items[fences[0]].text
        if fences and parts.items[fences[0]].lang.casefold() in _SHELL_LANGS and (
                command is None or parts.items[fences[0]].text.strip() == command.strip()):
            parts.request.add(fences[0])  # the rendered echo of the command
        if not isinstance(command, str) or not command.strip():
            return {}, False
        arguments = {"command": command.strip()}
        if background:
            arguments["run_in_background"] = True
        return arguments, True
    if raw is not None:
        return dict(raw), True
    if name == _GLOB_SEARCH:
        query = re.search(r'Searched (?:codebase|files) "([^"]*)"', rest)
        return ({"summary": rest} if rest else {}), bool(
            query is not None and query.group(1).strip())
    lead = _lead(parts)
    if lead and len(lead) < len(parts.items) and parts.items[len(lead)].text in {"Result:", "Error:"}:
        # Older header layouts print the input, then a Result:/Error: label.
        parts.request.update(lead)
        arguments = {"input": "\n".join(parts.items[index].text for index in lead)}
        if rest:
            arguments["summary"] = rest
        return arguments, False
    if name == "grep":
        for index in _lead(parts):
            option = re.match(r"^Output mode:\s*(?P<mode>\S+)$", parts.items[index].text)
            if option:
                parts.request.add(index)
                return {"summary": rest, "output_mode": option.group("mode")}, False
    return ({"summary": rest} if rest else {}), False


def _status(name: str, output: str | None) -> str:
    if output is None:
        return "unknown"
    if _TOOL_ERROR.search(output):
        return "error"
    if name in _CODEX_EXIT_TOOLS:
        match = _EXIT_LINE.search(output)
        if match:
            return "success" if int(match.group(1)) == 0 else "error"
        return "unknown"
    if name in _CLAUDE_EXIT_TOOLS:
        # No success rule: 1 of 20 sampled "output, no error marker" blocks
        # was an auto-mode refusal that never ran (A1 point 4 fallback).
        match = _CLAUDE_EXIT.match(output)
        if match:
            return "success" if int(match.group(1)) == 0 else "error"
    if name == _GLOB_SEARCH and output.strip():
        return "success"
    return "unknown"


def parse_rendered_parts(name: str | None, rest: str, after: str) -> RenderedCall:
    """Request and output from a tool name, its summary text and the text after it.

    Older exports without ``<tool-use>`` markup render the same pieces in
    their own layout; they share this parser.
    """
    parts = _Parts(rest=rest, items=_items(after))
    _parse_sections(parts)
    arguments, complete = _request(name or "", parts)
    arguments = decode_rendered_arguments(arguments)
    output_lines = [item.text for index, item in enumerate(parts.items)
                    if index not in parts.request and item.kind != "label"]
    output = "\n".join(output_lines).strip() or None
    status = _status(name or "", output)
    if any(item.kind == "label" and item.text == "Error:" for item in parts.items):
        status = "error"
    return RenderedCall(name, arguments, complete, output, status)


def parse_rendered_block(body: str, tool_name: str | None = None) -> RenderedCall | None:
    """Request and output of one rendered tool block; None when it is not one.

    ``tool_name`` (the indexed name) wins over the name in the block header.
    """
    split = _split(body)
    if split is None and tool_name == "textEditGroup":
        summary = _SUMMARY.search(body)
        if summary is not None:
            return parse_rendered_parts(tool_name, summary.group("text"), body[summary.end():])
    if split is None:
        return None
    header_name, rest, after = split
    return parse_rendered_parts(tool_name or header_name, rest, after)
