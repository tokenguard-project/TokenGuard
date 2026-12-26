"""The only observation module that knows the shapes of client record formats.

Restore the facts in a record without drawing detection conclusions.
"""

from __future__ import annotations

import ast
import html
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.engine.semantics.tools import (
    _ANTIGRAVITY_TOOLS,
    _CLAUDE_TOOLS,
    _COPILOT_CLI_TOOLS,
    _CODEX_TOOLS,
    _META_TOOLS,
    _OPENCODE_TOOLS,
    _PATCH_MARKERS,
    _PATCH_PATH,
    _PI_TOOLS,
    _SPECSTORY_TOOLS,
)


_XML_ROOT = re.compile(
    r"^\s*<(?P<name>[a-z][a-z0-9_]*)\b[^>]*>(?P<body>.*?)</(?P=name)>\s*$",
    re.DOTALL,
)
_XML_FIELD = re.compile(
    r"<(?P<name>[a-z][a-z0-9_-]*)\b[^>]*>(?P<value>.*?)</(?P=name)>",
    re.DOTALL,
)


def _cline_xml_parameters(tool_name: str, parameters: Any) -> Mapping[str, Any] | None:
    if not isinstance(parameters, str):
        return None
    root = _XML_ROOT.match(parameters)
    if root is None or root.group("name").casefold() != tool_name.casefold():
        return None
    fields: dict[str, Any] = {}
    for field in _XML_FIELD.finditer(root.group("body")):
        value = re.sub(r"<[^>]+>", "", field.group("value"))
        fields[field.group("name")] = html.unescape(value).strip()
    return fields or None


_SPECSTORY_SEPARATOR = re.compile(r"(?m)^[ \t]*[-_*]{3,}[ \t]*\r?$")
# The client's own API-failure lines; a message carrying one is not agent text.
_CLIENT_API_NOTICE = r"(?:You've hit your limit[^\r\n]*|API Error: [^\r\n]*)"
_SPECSTORY_CLIENT_NOTICE = re.compile(
    r"(?:Cancelled|Canceled|No response requested\.|" + _CLIENT_API_NOTICE +
    r"|The string to replace was not found in the file\.|Model supplied an ambiguous edit"
    r"|Error calling tool '[^'\r\n]*'\.|File not found(?:: [^\r\n]*)?"
    r"|Could not find file '[^'\r\n]*' in the workspace\.|The model made no changes to the file\."
    r"|Invalid: [^\r\n]*)"
)
_SPECSTORY_FENCE_LINE = re.compile(r"`{3,}[^\s`]*")


def agent_visible_text(content: str | None, protocol: str) -> str | None:
    text = content or ""
    if protocol in {"claude", "codex", "pi"}:
        return text
    if protocol == "cline":
        return re.sub(r"</?thinking>", "", text).strip()
    tags = {
        "specstory": "think",
        "apb": "think|thinking|tool_call|tool_response",
    }.get(protocol)
    if tags is None:
        return None
    text = re.sub(
        rf"<(?P<tag>{tags})\b[^>]*>.*?(?:</(?P=tag)\s*>|\Z)",
        "", text, flags=re.DOTALL | re.IGNORECASE,
    )
    if protocol == "specstory":
        kept = []
        dropped = False
        for segment in _SPECSTORY_SEPARATOR.split(text):
            stripped = segment.strip()
            if stripped and (
                _SPECSTORY_CLIENT_NOTICE.fullmatch(stripped)
                or all(
                    _SPECSTORY_FENCE_LINE.fullmatch(line.strip())
                    for line in segment.splitlines()
                    if line.strip()
                )
            ):
                # These are client notices that Cursor writes for failed tool calls (or a stray
                # code-fence marker left from tool output), not text the agent sent to the user;
                # SpecStory always puts them in a segment of their own.
                dropped = True
                continue
            kept.append(segment)
        text = "".join(kept).strip()
        if text:
            return text
        return None if dropped else ""
    return text.strip()


def _source_family(source: str, dialect: str) -> str:
    if source != "github":
        return ""
    normalized = dialect.casefold().strip()
    if "claude" in normalized:
        return "claude"
    if "codex" in normalized:
        return "codex"
    if "cline" in normalized:
        return "cline"
    if "specstory" in normalized:
        return "specstory"
    if normalized == "pi" or normalized.startswith(("pi-", "openclaw-pi")):
        return "pi"
    if "antigravity" in normalized:
        return "antigravity"
    if "opencode" in normalized:
        return "opencode"
    if "copilot_cli" in normalized or "copilot-cli" in normalized:
        return "copilot_cli"
    return ""


def _argv_command(argv: Any) -> str | None:
    """The command line of an argv list, e.g. Codex ``shell`` ``["bash", "-lc", "<command>"]``."""
    if not isinstance(argv, list) or not argv or not all(isinstance(item, str) for item in argv):
        return None
    if len(argv) >= 3 and argv[1] in {"-lc", "-c"}:
        return argv[-1]
    return " ".join(argv)


def _first_string(parameters: Mapping[str, Any] | None, *keys: str) -> str | None:
    if parameters is None:
        return None
    for key in keys:
        value = parameters.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _targets(parameters: Mapping[str, Any] | None, *keys: str) -> tuple[str, ...]:
    if parameters is None:
        return ()
    for key in keys:
        value = parameters.get(key)
        if isinstance(value, str) and value:
            return (value,)
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return tuple(value)
    return ()


def _patch_text(parameters: Any, parameters_raw: Any) -> str | None:
    if isinstance(parameters, Mapping):
        patch = parameters.get("patch")
        if isinstance(patch, str):
            return patch
    if isinstance(parameters, str) and "*** " in parameters:
        return parameters
    if isinstance(parameters_raw, str) and "*** " in parameters_raw:
        try:
            decoded = json.loads(parameters_raw)
        except json.JSONDecodeError:
            return parameters_raw
        if isinstance(decoded, Mapping) and isinstance(decoded.get("patch"), str):
            return decoded["patch"]
    return None


def _patch_targets(patch: str | None) -> tuple[str, ...]:
    """Every path a complete patch writes, Move sources and targets included.

    A patch without its envelope, without a file header, or with a header
    line this parser does not know is incomplete: it returns ``()`` so the
    call counts as an unknown change, never as a write of fewer files.
    """
    if patch is None:
        return ()
    lines = patch.strip().splitlines()
    if len(lines) < 2 or lines[0].strip() != "*** Begin Patch" or lines[-1].strip() != "*** End Patch":
        return ()
    found: list[str] = []
    for line in lines:
        match = _PATCH_PATH.match(line)
        if match:
            path = match.group(1).strip()
            if path not in found:
                found.append(path)
        elif line.startswith("*** ") and line.strip() not in _PATCH_MARKERS:
            return ()
    return tuple(found)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


_READ_DEFAULT_LIMIT = 2000


Range = tuple[int, int | None]
"""1-based inclusive lines; ``end=None`` runs to the end of the file."""

PageRange = tuple[str, int, int]
"""``("pages", first, last)``: a PDF read's 1-based inclusive page range."""

_PAGE_MARK = "pages"


def _page_range(value: Any) -> tuple[int, int] | None:
    """``"1-5"`` or ``"7"`` -> 1-based inclusive page range; anything else is unknown."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", value)
    if match is None:
        return None
    start = int(match.group(1))
    end = int(match.group(2) or start)
    if start < 1 or end < start:
        return None
    return start, end


def _tool_read_range(adapted: "AdaptedCall") -> Range | PageRange | None:
    if not adapted.request_complete:
        return None  # the export lost the range (A1)
    parameters = _mapping(adapted.parameters)
    if parameters.get("pages") is not None:
        pages = _page_range(parameters.get("pages"))
        return (_PAGE_MARK, pages[0], pages[1]) if pages is not None else None
    if adapted.family == "specstory" and parameters.get("whole_file") is True:
        return 1, None
    if adapted.family == "copilot_cli":
        start, end = parameters.get("startLine"), parameters.get("endLine")
        if isinstance(start, int) and isinstance(end, int) and 1 <= start <= end:
            return start, end
        pair = parameters.get("view_range")
        if (isinstance(pair, list) and len(pair) == 2
                and all(isinstance(item, int) and not isinstance(item, bool) for item in pair)
                and 1 <= pair[0] <= pair[1]):
            return pair[0], pair[1]
    if adapted.family == "antigravity":
        start, end = parameters.get("StartLine"), parameters.get("EndLine")
        if isinstance(start, int) and isinstance(end, int) and 1 <= start <= end:
            return start, end
        if isinstance(start, int) and start >= 1 and end is None:
            return start, None
    offset, limit = parameters.get("offset"), parameters.get("limit")
    if offset is not None and (not isinstance(offset, int) or offset < 0):
        return None
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        return None
    start = max(int(offset or 1), 1)
    if limit is None:
        if (adapted.tool_action.tool_name != "Read" or adapted.source != "github"
                or adapted.family == "specstory"):
            return None
        limit = _READ_DEFAULT_LIMIT
    return start, start + int(limit) - 1


def _camelcase_edit_strings(parameters: Mapping[str, Any]) -> tuple[Any, Any]:
    """The (old, new) strings of a single edit under any of the clients' key
    spellings; ``None`` where a spelling is absent."""
    for old_key, new_key in (
        ("oldString", "newString"),
        ("old_str", "new_str"),
        ("oldText", "newText"),
        ("Target", "Replacement"),
        ("TargetContent", "ReplacementContent"),
    ):
        old = parameters.get(old_key)
        new = parameters.get(new_key)
        if isinstance(old, str) or isinstance(new, str):
            return old, new
    return None, None


_JS_IDENTIFIER = r"[A-Za-z_$][\w$]*"
_JS_IDENTIFIER_RE = re.compile(_JS_IDENTIFIER)
_JS_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_JS_STRING_LITERAL = r"""(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')"""
_JS_RUNTIME_WORDS = frozenset({"require", "import", "process", "Deno", "Bun"})
_JS_FAIL = object()


def _js_string_at(code: str, index: int) -> tuple[str, int] | None:
    quote = code[index]
    end = index + 1
    while end < len(code):
        if code[end] == "\\":
            end += 2
            continue
        if code[end] == quote:
            try:
                value = ast.literal_eval(code[index:end + 1])
            except (ValueError, SyntaxError):
                return None
            return (value, end + 1) if isinstance(value, str) else None
        end += 1
    return None


def _js_skip_quoted(code: str, index: int) -> int | None:
    """Index just past a ``'``/``"`` string, or ``None`` when unterminated."""
    end = _js_string_at(code, index)
    return None if end is None else end[1]


def _js_skip_comment(code: str, index: int) -> int | None:
    """Index past a ``//`` or ``/* */`` comment; ``index`` itself when not one."""
    if code.startswith("//", index):
        end = code.find("\n", index + 2)
        return len(code) if end == -1 else end + 1
    if code.startswith("/*", index):
        end = code.find("*/", index + 2)
        return None if end == -1 else end + 2
    return index


def _js_skip_template(code: str, index: int, calls: list[tuple[str, str]]) -> int | None:
    """Index past a backtick template; ``${}`` expressions are code and are
    scanned for ``tools.*`` call sites like the rest of the program."""
    index += 1
    while index < len(code):
        char = code[index]
        if char == "\\":
            index += 2
            continue
        if char == "`":
            return index + 1
        if code.startswith("${", index):
            index = _js_scan_calls(code, index + 2, calls, expression=True)
            if index is None:
                return None
            continue
        index += 1
    return None


def _js_arg_span(code: str, index: int,
                 calls: list[tuple[str, str]]) -> tuple[str | None, int | None]:
    """``(arg_text, end)`` for the call whose ``(`` sits at index."""
    depth = 1
    start = index + 1
    index = start
    while index < len(code):
        char = code[index]
        if char == "/":
            end = _js_skip_comment(code, index)
            if end is None:
                return None, None
            if end != index:
                index = end
                continue
        elif char in "\"'":
            end = _js_skip_quoted(code, index)
            if end is None:
                return None, None
            index = end
            continue
        elif char == "`":
            end = _js_skip_template(code, index, calls)
            if end is None:
                return None, None
            index = end
            continue
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if not depth:
                return code[start:index], index + 1
        index += 1
    return None, None


def _js_tool_call_at(code: str, index: int, calls: list[tuple[str, str]]) -> int | None:
    """Parse ``.<name>(<arg>)`` right after a ``tools`` identifier."""
    while index < len(code) and code[index].isspace():
        index += 1
    if index >= len(code) or code[index] != ".":
        return None
    index += 1
    while index < len(code) and code[index].isspace():
        index += 1
    name = _JS_IDENTIFIER_RE.match(code, index)
    if name is None:
        return None
    index = name.end()
    while index < len(code) and code[index].isspace():
        index += 1
    if index >= len(code) or code[index] != "(":
        return None
    arg, end = _js_arg_span(code, index, calls)
    if arg is None or end is None:
        return None
    calls.append((name.group(), arg))
    return end


def _js_scan_calls(code: str, index: int, calls: list[tuple[str, str]],
                   *, expression: bool = False) -> int | None:
    """Walk code-state appending ``(name, arg_text)`` for every ``tools.<name>(...)``.

    Returns the index where the region ends — after the ``}`` closing an
    ``expression`` region (a template ``${}``) — or ``None`` when the program
    is opaque: a runtime reference (``require``/``import``/``process``/
    ``Deno``/``Bun``), a ``tools`` use that is not a plain member call, or an
    unterminated lexical item.  Strings, templates, and comments never
    contain call sites.
    """
    depth = 0
    while index < len(code):
        char = code[index]
        if char == "/":
            end = _js_skip_comment(code, index)
            if end is None:
                return None
            if end != index:
                index = end
                continue
            index += 1
            continue
        if char in "\"'":
            end = _js_skip_quoted(code, index)
            if end is None:
                return None
            index = end
            continue
        if char == "`":
            end = _js_skip_template(code, index, calls)
            if end is None:
                return None
            index = end
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            if expression and depth == 0:
                return index + 1
            depth -= 1
        else:
            word = _JS_IDENTIFIER_RE.match(code, index)
            if word is not None:
                name = word.group()
                if name in _JS_RUNTIME_WORDS:
                    return None
                if name == "tools":
                    prev = index - 1
                    while prev >= 0 and code[prev] in " \t":
                        prev -= 1
                    if prev >= 0 and code[prev] == ".":
                        return None
                    index = _js_tool_call_at(code, word.end(), calls)
                    if index is None:
                        return None
                    continue
                index = word.end()
                continue
        index += 1
    return None if expression else index


def _js_code_mask(code: str) -> str:
    """``code`` with strings, templates, and comments blanked (same length),
    so ``const`` declarations are spotted only in code regions."""
    mask = list(code)
    index = 0
    while index < len(code):
        char = code[index]
        end = None
        if char == "/":
            end = _js_skip_comment(code, index)
            end = None if end == index else end
        elif char in "\"'":
            end = _js_skip_quoted(code, index)
        elif char == "`":
            end = _js_skip_template(code, index, [])
        if end is not None:
            for i in range(index, end):
                if not mask[i].isspace():
                    mask[i] = " "
            index = end
            continue
        index += 1
    return "".join(mask)


_JS_CONST_DECL = re.compile(rf"(?:^|[;{{}}\n])\s*const\s+({_JS_IDENTIFIER})\s*=")


def _js_const_bindings(code: str, mask: str) -> dict[str, Any]:
    """``const NAME = <literal>`` declarations; only ``const`` is bound since a
    ``let``/``var`` may be reassigned before the call reads it."""
    bindings: dict[str, Any] = {}
    for decl in _JS_CONST_DECL.finditer(mask):
        name = decl.group(1)
        if name in bindings:
            continue
        value, end = _js_value_at(code, decl.end(), bindings)
        if value is _JS_FAIL:
            continue
        tail = code[end:].lstrip()[:1]
        if tail and tail not in ";,)}":
            continue
        bindings[name] = value
    return bindings


_JS_TEMPLATE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f",
                        "v": "\v", "0": "\0", "`": "`", "\\": "\\", "$": "$",
                        "'": "'", '"': '"'}


def _js_template_literal(code: str, index: int) -> tuple[Any, int]:
    """A backtick literal's value — only without ``${}`` interpolation."""
    index += 1
    pieces: list[str] = []
    while index < len(code):
        char = code[index]
        if char == "\\":
            if index + 1 >= len(code) or code[index + 1] not in _JS_TEMPLATE_ESCAPES:
                return _JS_FAIL, index
            pieces.append(_JS_TEMPLATE_ESCAPES[code[index + 1]])
            index += 2
            continue
        if code.startswith("${", index):
            return _JS_FAIL, index
        if char == "`":
            return "".join(pieces), index + 1
        pieces.append(char)
        index += 1
    return _JS_FAIL, index


def _js_value_at(code: str, index: int, bindings: Mapping[str, Any]) -> tuple[Any, int]:
    """``(value, end)`` for a JS literal at index, else ``(_JS_FAIL, index)``."""
    while index < len(code) and code[index].isspace():
        index += 1
    if index >= len(code):
        return _JS_FAIL, index
    char = code[index]
    if char in "\"'":
        got = _js_string_at(code, index)
        return got if got is not None else (_JS_FAIL, index)
    if char == "`":
        return _js_template_literal(code, index)
    if char == "{":
        fields: dict[str, Any] = {}
        index += 1
        while True:
            while index < len(code) and code[index].isspace():
                index += 1
            if index >= len(code):
                return _JS_FAIL, index
            if code[index] == "}":
                return fields, index + 1
            if code[index] in "\"'":
                got = _js_string_at(code, index)
                if got is None:
                    return _JS_FAIL, index
                key, index = got
            else:
                word = _JS_IDENTIFIER_RE.match(code, index)
                if word is None:
                    return _JS_FAIL, index
                key, index = word.group(), word.end()
            while index < len(code) and code[index].isspace():
                index += 1
            if index < len(code) and code[index] == ":":
                value, index = _js_value_at(code, index + 1, bindings)
                if value is _JS_FAIL:
                    return _JS_FAIL, index
            elif key in bindings:
                value = bindings[key]
            else:
                return _JS_FAIL, index
            fields[key] = value
            while index < len(code) and code[index].isspace():
                index += 1
            if index >= len(code):
                return _JS_FAIL, index
            if code[index] == ",":
                index += 1
                continue
            if code[index] == "}":
                return fields, index + 1
            return _JS_FAIL, index
    if char == "[":
        items: list[Any] = []
        index += 1
        while True:
            while index < len(code) and code[index].isspace():
                index += 1
            if index >= len(code):
                return _JS_FAIL, index
            if code[index] == "]":
                return items, index + 1
            value, index = _js_value_at(code, index, bindings)
            if value is _JS_FAIL:
                return _JS_FAIL, index
            items.append(value)
            while index < len(code) and code[index].isspace():
                index += 1
            if index >= len(code):
                return _JS_FAIL, index
            if code[index] == ",":
                index += 1
                continue
            if code[index] == "]":
                return items, index + 1
            return _JS_FAIL, index
    number = _JS_NUMBER_RE.match(code, index)
    if number is not None:
        literal = number.group()
        return (float(literal) if any(c in literal for c in ".eE") else int(literal)), number.end()
    word = _JS_IDENTIFIER_RE.match(code, index)
    if word is not None:
        name = word.group()
        if name in ("true", "false"):
            return name == "true", word.end()
        if name in ("null", "undefined"):
            return None, word.end()
        if name in bindings:
            return bindings[name], word.end()
    return _JS_FAIL, index


def _js_decode_argument(text: str, bindings: Mapping[str, Any]) -> Any:
    """A call argument's value when it is one decodable literal."""
    value, end = _js_value_at(text, 0, bindings)
    if value is _JS_FAIL or text[end:].strip():
        return _JS_FAIL
    return value


_JS_COMMAND_KEYS = ("cmd", "command", "script")


def _decoded_tool_member(name: str, argument: Any) -> tuple[str, dict[str, Any]]:
    """The call a decoded ``tools.<name>(<arg>)`` site makes, by argument shape:
    a command field is a shell call, a ``*** Begin Patch`` body is an
    ``apply_patch``, a ``session_id`` address writes to a live session, and
    anything else stays opaque."""
    if isinstance(argument, dict):
        for key in _JS_COMMAND_KEYS:
            if key not in argument:
                continue
            command = argument[key]
            if isinstance(command, str):
                if not command.strip():
                    break
            elif isinstance(command, list):
                command = _argv_command(command)
                if command is None:
                    break
            else:
                break
            params: dict[str, Any] = {"cmd": command}
            workdir = argument.get("workdir", argument.get("cwd"))
            if isinstance(workdir, str) and workdir:
                params["workdir"] = workdir
            return "exec_command", params
        for value in argument.values():
            if isinstance(value, str) and "*** Begin Patch" in value:
                return "apply_patch", {"patch": value}
        if "session_id" in argument:
            return "write_stdin", dict(argument)
        return "generic_tool", {"tool": name, "arguments": dict(argument)}
    if isinstance(argument, str) and "*** Begin Patch" in argument:
        return "apply_patch", {"patch": argument}
    return "generic_tool", {"tool": name, "arguments": argument}


def codex_exec_nested_calls(code: Any) -> tuple[tuple[str, dict[str, Any]], ...] | None:
    """Every ``tools.*`` call site in a Codex code-mode ``exec`` script, decoded
    to canonical operation members by argument shape — or ``None`` when any
    call site or any argument is not a decodable literal (variables, ``${}``
    interpolation, computed expressions all leave the whole program unknown).
    Members carry the canonical names ``exec_command``/``apply_patch``/
    ``write_stdin``; decodable calls that fit no known shape come back as
    ``generic_tool`` with their decoded arguments."""
    if not isinstance(code, str):
        return None
    calls: list[tuple[str, str]] = []
    if _js_scan_calls(code, 0, calls) is None or not calls:
        return None
    bindings = _js_const_bindings(code, _js_code_mask(code))
    members = []
    for name, arg in calls:
        value = _js_decode_argument(arg, bindings)
        if value is _JS_FAIL:
            return None
        members.append(_decoded_tool_member(name, value))
    return tuple(members)


def codex_exec_shell_commands(code: Any) -> list[str]:
    """Decoded shell command strings inside ``exec`` JavaScript — literal
    ``cmd``/``command``/``script`` fields of any ``tools.*`` call site."""
    calls: list[tuple[str, str]] = []
    if not isinstance(code, str) or _js_scan_calls(code, 0, calls) is None:
        return []
    bindings = _js_const_bindings(code, _js_code_mask(code))
    commands = []
    for name, arg in calls:
        member = _decoded_tool_member(name, _js_decode_argument(arg, bindings))
        if member[0] == "exec_command":
            commands.append(member[1]["cmd"])
    return commands


def codex_exec_single_call(code: Any) -> tuple[str, dict[str, Any]] | None:
    """The member one decoded single-call ``exec`` script makes."""
    calls = codex_exec_nested_calls(code)
    if calls is None or len(calls) != 1:
        return None
    name, params = calls[0]
    return None if name == "generic_tool" else (name, params)


def codex_exec_calls(code: Any) -> tuple[tuple[str, dict[str, Any]], ...] | None:
    """All decoded members of an ``exec`` script, else ``None``."""
    return codex_exec_nested_calls(code)


@dataclass
class _FormatCall:
    """Operation fields before common action identity and path handling."""

    action_tool_name: str
    action_parameters: Any
    cwd: str | None
    operation: str = "generic_tool"
    command: str | None = None
    read_targets: tuple[str, ...] = ()
    write_targets: tuple[str, ...] | None = None
    nested_calls: tuple[tuple[str, dict[str, str]], ...] = ()


def _adapt_claude(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> _FormatCall:
    """Restore Claude operation fields from recorded name and arguments."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    result.operation, mapped_tool_name, path_effect = _CLAUDE_TOOLS[normalized_name]
    result.action_tool_name = mapped_tool_name or raw_name or "unknown"
    if result.operation == "shell_command":
        result.command = _first_string(params_map, "command", "cmd")
        result.write_targets = None
        result.action_parameters = (
            {"command": result.command} if result.command is not None else parameters
        )
    elif path_effect == "read":
        result.read_targets = _targets(params_map, "file_path", "path", "notebook_path")
    else:
        targets = _targets(params_map, "file_path", "path", "notebook_path")
        result.write_targets = targets or None
    return result


def _adapt_pi(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> _FormatCall:
    """Restore Pi/OpenClaw operation fields from recorded name and arguments."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    mapped_operation, mapped_tool_name, path_effect = _PI_TOOLS[normalized_name]
    if mapped_operation == "shell_command":
        # Only a real local command is a shell call. A code-mode or empty
        # ``exec`` stays generic, as the product's OpenClaw route also
        # refuses to prove it equivalent to a local command.
        result.command = _first_string(params_map, "command", "cmd")
        if result.command is not None:
            result.operation = mapped_operation
            result.action_tool_name = mapped_tool_name
            result.cwd = _first_string(params_map, "workdir", "cwd") or trace_cwd
            result.action_parameters = {"command": result.command}
            result.write_targets = None
    elif path_effect == "read":
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        result.read_targets = _targets(params_map, "path", "file_path", "file")
    else:
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        targets = _targets(params_map, "path", "file_path", "file")
        result.write_targets = targets or None
    if normalized_name == "subagent" and result.operation == "subagent":
        # Pi uses one raw ``subagent`` endpoint both to create a workflow and to
        # address an existing agent.  The action/id/message shape is a follow-up
        # or query of that existing agent; workflowScript/cwd/async create one.
        if (params_map or {}).get("action") is not None and (params_map or {}).get("id") is not None:
            result.action_tool_name = "task_followup"
    return result


def _multi_edit_targets(parameters: Mapping[str, Any], list_key: str, path_key: str) -> tuple[str, ...]:
    """The per-entry file paths of one multi-replace call, in recorded order."""
    entries = parameters.get(list_key)
    if not isinstance(entries, list):
        return ()
    found: list[str] = []
    for entry in entries:
        if isinstance(entry, Mapping) and isinstance(entry.get(path_key), str) and entry[path_key]:
            if entry[path_key] not in found:
                found.append(entry[path_key])
    return tuple(found)


def _adapt_antigravity(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> _FormatCall:
    """Restore Antigravity operation fields from recorded name and arguments."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    mapped_operation, mapped_tool_name, path_effect = _ANTIGRAVITY_TOOLS[normalized_name]
    if mapped_operation == "shell_command":
        result.command = _first_string(params_map, "CommandLine")
        if result.command is not None:
            result.operation = mapped_operation
            result.action_tool_name = mapped_tool_name
            result.cwd = _first_string(params_map, "Cwd") or trace_cwd
            result.action_parameters = {"command": result.command}
            result.write_targets = None
    elif path_effect == "read":
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        result.read_targets = _targets(params_map, "AbsolutePath", "Path", "file_path", "path")
    elif mapped_operation in {"remote_search", "remote_fetch", "subagent"}:
        result.operation = mapped_operation
    else:
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        targets = _targets(params_map, "TargetFile", "Path", "file_path", "path")
        result.write_targets = targets or None
    return result


def _adapt_copilot_cli(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> _FormatCall:
    """Restore Copilot CLI operation fields from recorded name and arguments."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    if normalized_name == "session_store_sql":
        query = _first_string(params_map, "query", "sql") or ""
        if not re.match(r"\s*(?:SELECT|PRAGMA|query)\b", query, re.IGNORECASE):
            return result
    if normalized_name == "memory":
        # The memory store is a file tree addressed by /memories paths, edited
        # through the text-editor commands; an unknown command stays generic.
        mapped = {
            "view": ("file_read", "Read", "read"),
            "create": ("file_write", "Write", "write"),
            "str_replace": ("file_edit", "Edit", "write"),
            "delete": ("file_delete", "Delete", "write"),
        }.get(_first_string(params_map, "command") or "")
        if mapped is None:
            return result
        result.operation, result.action_tool_name, path_effect = mapped
        targets = _targets(params_map, "path")
        if path_effect == "read":
            result.read_targets = targets
        else:
            result.write_targets = targets or None
        return result
    mapped_operation, mapped_tool_name, path_effect = _COPILOT_CLI_TOOLS[normalized_name]
    if mapped_operation == "shell_command":
        result.command = _first_string(params_map, "command", "cmd")
        if result.command is not None:
            result.operation = mapped_operation
            result.action_tool_name = mapped_tool_name
            result.cwd = _first_string(params_map, "workdir", "cwd") or trace_cwd
            result.action_parameters = {"command": result.command}
            result.write_targets = None
    elif mapped_operation == "patch":
        # The patch rides in the ``input`` argument; calls whose log lost the
        # arguments stay an unknown change, never a write of fewer files.
        result.operation = "patch"
        result.action_tool_name = "Edit"
        patch = _first_string(params_map, "input") or _patch_text(parameters, None)
        result.write_targets = _patch_targets(patch) or None
    elif mapped_operation == "subagent":
        result.operation = "subagent"
    elif mapped_operation in {"bookkeeping", "lint_check"}:
        result.operation = mapped_operation
    elif path_effect == "read":
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        result.read_targets = _targets(params_map, "filePath", "file_path", "path")
    elif mapped_operation == "file_edit":
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        if normalized_name == "multi_replace_string_in_file":
            targets = _multi_edit_targets(params_map or {}, "replacements", "filePath")
        else:
            targets = _targets(params_map, "filePath", "file_path", "path")
        result.write_targets = targets or None
    else:
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        targets = _targets(params_map, "filePath", "file_path", "path")
        result.write_targets = targets or None
    return result


def _adapt_opencode(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> _FormatCall:
    """Restore OpenCode operation fields from recorded name and arguments."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    mapped_operation, mapped_tool_name, path_effect = _OPENCODE_TOOLS[
        "context7_*" if normalized_name.startswith("context7_") else normalized_name]
    if mapped_operation == "shell_command":
        result.command = _first_string(params_map, "command", "cmd")
        if result.command is not None:
            result.operation = mapped_operation
            result.action_tool_name = mapped_tool_name
            result.cwd = _first_string(params_map, "workdir", "cwd") or trace_cwd
            result.action_parameters = {"command": result.command}
            result.write_targets = None
    elif mapped_operation == "patch":
        result.operation = "patch"
        result.action_tool_name = "Edit"
        patch = _first_string(params_map, "patchText") or _patch_text(parameters, None)
        result.write_targets = _patch_targets(patch) or None
    elif mapped_operation == "subagent":
        result.operation = "subagent"
    elif mapped_operation == "bookkeeping":
        result.operation = "bookkeeping"
    elif path_effect == "read":
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        result.read_targets = _targets(params_map, "filePath", "file_path", "path")
    else:
        result.operation = mapped_operation
        result.action_tool_name = mapped_tool_name
        targets = _targets(params_map, "filePath", "file_path", "path")
        result.write_targets = targets or None
    return result


def _adapt_codex(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
    arguments_raw: Any,
) -> _FormatCall:
    """Restore Codex operation fields, decoding only the fixed single-call wrapper."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    if normalized_name in _CODEX_TOOLS:
        mapped = _CODEX_TOOLS[normalized_name]
        result.operation = (mapped.get(_mapping(parameters).get("type"), "generic_tool")
                            if isinstance(mapped, dict) else mapped)
    elif normalized_name in {"exec_command", "shell_command"}:
        result.operation = "shell_command"
        result.action_tool_name = "Bash"
        result.command = _first_string(
            params_map, "cmd" if normalized_name == "exec_command" else "command"
        )
        result.cwd = _first_string(params_map, "workdir", "cwd") or trace_cwd
        result.action_parameters = {"command": result.command} if result.command is not None else parameters
        result.write_targets = None
    elif normalized_name == "apply_patch":
        result.operation = "patch"
        result.action_tool_name = "Edit"
        patch = _patch_text(parameters, arguments_raw)
        targets = _patch_targets(patch)
        result.write_targets = targets or None
    elif normalized_name == "exec" and (isinstance(parameters, str) or isinstance((params_map or {}).get("code"), str)):
        # Codex code mode wraps its real calls in ``exec`` JavaScript: decode
        # every ``tools.*`` call site by argument shape; a single call adapts
        # as that tool's direct call, several adapt as a ``compound_tool``,
        # and anything undecodable stays a ``generic_tool``.
        code = parameters if isinstance(parameters, str) else params_map["code"]
        calls = codex_exec_nested_calls(code)
        if calls is not None and len(calls) == 1 and calls[0][0] != "generic_tool":
            name, params = calls[0]
            if name == "exec_command":
                result.operation = "shell_command"
                result.action_tool_name = "Bash"
                result.command = params["cmd"]
                result.cwd = params.get("workdir") or trace_cwd
                result.action_parameters = {"command": result.command}
                result.write_targets = None
            elif name == "apply_patch":
                result.operation = "patch"
                result.action_tool_name = "Edit"
                result.write_targets = _patch_targets(params["patch"]) or None
            elif name == "write_stdin":
                result.operation = "process_io"
                result.action_tool_name = "write_stdin"
                result.action_parameters = dict(params)
        elif calls is not None and len(calls) > 1:
            result.operation = "compound_tool"
            result.nested_calls = calls
    elif normalized_name == "update_plan":
        result.operation = "bookkeeping"
    elif normalized_name == "write_stdin":
        result.operation = "process_io"
    elif normalized_name in {"web_search", "search_query"}:
        result.operation = "remote_search"
    elif normalized_name in {"web_fetch", "fetch_webpage"}:
        result.operation = "remote_fetch"
    elif normalized_name in {
        "spawn_agent", "spawn_subagent", "agent", "task",
    }:
        result.operation = "subagent"
    elif normalized_name in _META_TOOLS:
        result.operation = "agent_meta"
    return result


def _adapt_cline(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> _FormatCall:
    """Restore Cline operation fields from recorded name and arguments."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    xml_parameters = _cline_xml_parameters(raw_name or "", parameters)
    result.action_parameters = params_map or xml_parameters
    if normalized_name == "execute_command":
        result.command = _first_string(result.action_parameters, "command")
        if result.command is not None:
            result.operation = "shell_command"
            result.action_tool_name = "Bash"
            result.action_parameters = {"command": result.command}
            result.write_targets = None
    elif normalized_name == "read_file" and _first_string(
        result.action_parameters, "path", "file_path"
    ):
        result.operation = "file_read"
        result.action_tool_name = "Read"
        result.read_targets = _targets(result.action_parameters, "path", "file_path")
    elif normalized_name in {"list_files", "search_files", "list_code_definition_names"} and _first_string(
        result.action_parameters, "path"
    ):
        result.operation = "list_files" if normalized_name == "list_files" else "search"
    elif (
        normalized_name == "write_to_file"
        and _first_string(result.action_parameters, "path", "file_path")
        and result.action_parameters is not None
        and isinstance(result.action_parameters.get("content"), str)
    ):
        result.operation = "file_write"
        result.action_tool_name = "Write"
        result.write_targets = _targets(result.action_parameters, "path", "file_path") or None
    elif (
        normalized_name in {"replace_in_file", "apply_diff"}
        and _first_string(result.action_parameters, "path", "file_path")
        and result.action_parameters is not None
        and (
            isinstance(result.action_parameters.get("diff"), str)
            or all(
                isinstance(result.action_parameters.get(key), str)
                for key in ("search", "replace")
            )
        )
    ):
        result.operation = "file_edit"
        result.action_tool_name = "Edit"
        result.write_targets = _targets(result.action_parameters, "path", "file_path") or None
    return result


def _adapt_specstory(
    raw_name: str | None,
    normalized_name: str,
    parameters: Any,
    params_map: Mapping[str, Any] | None,
    trace_cwd: str | None,
) -> _FormatCall:
    """Restore SpecStory operation fields from recorded name and arguments."""
    result = _FormatCall(raw_name or "unknown", parameters, trace_cwd)
    # A1 already reduced the rendered block to request fields.
    result.operation, mapped_name = _SPECSTORY_TOOLS[raw_name]
    result.action_tool_name = mapped_name or raw_name or "unknown"
    targets = _targets(params_map, "file_path", "file_paths", "path", "dirPath")
    if result.operation == "shell_command":
        result.command = _first_string(params_map, "command", "cmd")
        result.cwd = _first_string(params_map, "workdir", "cwd") or trace_cwd
        result.action_parameters = {"command": result.command} if result.command is not None else parameters
    elif result.operation == "file_read":
        result.read_targets = targets
    elif result.operation == "patch":
        patch = _patch_text(parameters, None)
        result.write_targets = _patch_targets(patch) or targets or None
    elif result.operation in {"file_write", "file_edit", "file_delete", "notebook_edit"}:
        result.write_targets = targets or None
    return result
