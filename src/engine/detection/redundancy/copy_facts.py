"""Strict B.1 repeated-copy facts (the signed m0725 increment).

B.1 counts a write after which the file is exactly as before.  A plain file
copy ``S -> T`` repeated while neither ``S`` nor ``T`` changes in between is
such a write: the first successful copy made ``T`` equal to ``S``, so the
second copy puts the same bytes back.  The proof below reads only

* the recorded command text: copy head, operand direction, quoting, options;
* the platform path spelling (Windows is case-insensitive, POSIX is not);
* the recorded call/return status and call order;
* the recorded state of every call in the window (writes, failed results,
  human user messages).

It never reads a trace id, unit id, label, harness name, repository or any
pre-computed prediction.  Forms that are not a plain file-to-file copy
(directories/recursion, dry runs, extra actions, ``mv``/``rsync``/``scp``)
abstain.  A substantive human turn, a failed call, or an intervening write or
unknown-effect call that cannot be shown harmless also abstains.
"""
from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field

COPY_HEADS = frozenset({"copy-item", "cpi", "cp", "copy"})
# Not a plain file-to-file copy, or it removes the source: never a repeat.
UNSUPPORTED_COPY_HEADS = frozenset({
    "xcopy", "robocopy", "rsync", "scp", "install", "mv", "move", "move-item",
    "ln", "link",
})
READONLY_HEADS = frozenset({
    "get-item", "get-content", "get-childitem", "get-filehash", "test-path",
    "resolve-path", "select-object", "select-string", "where-object",
    "measure-object", "format-table", "format-list", "out-string",
    "write-output", "echo", "printf", "write-host", "dir", "ls", "stat",
    "head", "tail", "cat", "wc", "sha256sum", "md5sum", "shasum", "rg",
    "grep", "egrep", "fgrep", "od", "xxd", "diff", "cmp", "type", "pwd",
    "get-location", "whoami", "hostname",
})
RENDER_HEADS = frozenset({
    "openscad", "ffmpeg", "convert", "magick", "import", "screencapture",
    "sox", "rsvg-convert", "inkscape",
})
ACTION_HEADS = frozenset({
    "invoke-item", "start-process", "xdg-open", "open", "explorer", "code",
    "subl",
})
WRITE_HEADS = frozenset({
    "set-content", "add-content", "out-file", "new-item", "remove-item",
    "move-item", "rename-item", "clear-content", "tee-object", "tee", "mv",
    "rm", "del", "erase", "rmdir", "mkdir", "touch", "truncate", "chmod",
    "chown", "attrib", "cp", "copy", "copy-item", "ln", "link",
})
_NAMED_PATH_FLAGS = frozenset({
    "-path", "-literalpath", "-destination", "-filepath", "-target",
})
_COPY_ITEM_BENIGN_FLAGS = frozenset({"-force", "-verbose", "-passthru"})
_CP_BENIGN_FLAGS = frozenset({"-f", "--force", "-v", "--verbose"})
_UNSAFE_FLAGS = frozenset({
    "-whatif", "-recurse", "-container", "-filter", "-include", "-exclude",
    "-fromsession", "-tosession", "-n", "--no-clobber", "-u", "--update",
    "-a", "--archive", "-r", "-t", "--target-directory", "-l", "--link",
    "-h", "--dereference", "-b", "--backup", "-s", "--symbolic-link",
    "--parents", "--remove-destination", "--strip-trailing-slashes",
})
_GLOB_CHARS = re.compile(r"[*?\[\]{}]")
_PATH_NAME_CHAR = re.compile(r"[A-Za-z0-9_.\-]")
_VAR = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")
_ENV = re.compile(r"\$env:([A-Za-z_]\w*)|%([A-Za-z_]\w*)%", re.IGNORECASE)
_ASSIGN = re.compile(
    r"^\s*(?:\$([A-Za-z_]\w*)|([A-Za-z_]\w*))\s*=\s*(.+?)\s*$", re.S)
_REDIRECT_TOKEN = re.compile(r"^(?:1|2)?>{1,2}(?P<rest>.*)$")
_PY_OPEN_WRITE = re.compile(
    r"open\s*\(\s*(?:([A-Za-z_]\w*)|(['\"])(.*?)\2)\s*,\s*(['\"])[wax]", re.S)
_PY_ASSIGN = re.compile(r"([A-Za-z_]\w*)\s*=\s*(['\"])(.*?)\2", re.S)
_PY_DUMP = re.compile(
    r"json\.dump\s*\([^,]+,\s*open\s*\(\s*(['\"])(.*?)\1\s*,", re.S)
_PY_EVAL_HEADS = frozenset({"python", "python3", "py", "node", "nodejs", "perl"})


class Unresolved(ValueError):
    """The command form cannot be proven: the caller must abstain."""


@dataclass(frozen=True)
class Token:
    text: str
    expandable: bool = True


@dataclass
class CopyOp:
    src: str
    dst: str
    tool: str
    form: str


@dataclass
class ParsedCommand:
    copies: list[CopyOp] = field(default_factory=list)
    pre_writes: set[str] = field(default_factory=set)
    post_writes: set[str] = field(default_factory=set)
    actions: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    has_copy_head: bool = False


# ---------------------------------------------------------------------------
# Command text -> copy operations
# ---------------------------------------------------------------------------

def strip_heredoc_bodies(command: str) -> str:
    """Drop stdin bodies (``<<DELIM`` and PowerShell ``@" ... "@``).

    Heredoc text is data for a command, not shell syntax; a ``cp`` line inside
    one is not a copy call.  The opener line is kept, so the writing command
    itself is still classified.
    """
    lines = str(command or "").split("\n")
    kept: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        kept.append(line)
        match = re.search(r"@(['\"])\s*$", line)
        if match is None:
            index += 1
            continue
        terminator = match.group(1) + "@"
        index += 1
        while index < len(lines) and lines[index].strip() != terminator:
            index += 1
        index += 1
    lines = kept
    out: list[str] = []
    skipping: str | None = None
    for line in lines:
        if skipping is not None:
            if line.strip() == skipping:
                skipping = None
            continue
        out.append(line)
        match = re.search(r"<<-?\s*['\"]?([A-Za-z_]\w*)", line)
        if match is not None:
            skipping = match.group(1)
    return "\n".join(out)


def split_segments(command: str) -> list[str]:
    """Split top-level ``;``, newlines, ``&&``, ``||`` and pipelines.

    Quoted separators stay inside the segment; a single ``&`` stays too, so
    PowerShell's ``2>&1`` is not split.
    """
    out: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    index = 0
    text = command or ""
    while index < len(text):
        char = text[index]
        if quote is not None:
            buf.append(char)
            if char == quote:
                if index + 1 < len(text) and text[index + 1] == quote:
                    buf.append(text[index + 1])
                    index += 2
                    continue
                quote = None
        elif char in "'\"":
            quote = char
            buf.append(char)
        elif char == "\n" or char == ";":
            out.append("".join(buf))
            buf = []
        elif char == "|":
            if index + 1 < len(text) and text[index + 1] == "|":
                index += 1
            out.append("".join(buf))
            buf = []
        elif char == "&" and index + 1 < len(text) and text[index + 1] == "&":
            index += 1
            out.append("".join(buf))
            buf = []
        else:
            buf.append(char)
        index += 1
    out.append("".join(buf))
    return [segment for segment in (item.strip() for item in out) if segment]


def tokenize(segment: str) -> list[Token]:
    """Quote-aware tokens; ``expandable`` is false only for single-quoted text."""
    tokens: list[Token] = []
    buf: list[str] = []
    quote: str | None = None
    expandable = False
    started = False
    index = 0
    while index < len(segment):
        char = segment[index]
        if quote is not None:
            started = True
            if char == quote:
                if index + 1 < len(segment) and segment[index + 1] == quote:
                    buf.append(quote)
                    index += 2
                    continue
                quote = None
            else:
                buf.append(char)
        elif char in "'\"":
            quote = char
            started = True
            if char == '"':
                expandable = True
        elif char in " \t\r":
            if started:
                tokens.append(Token("".join(buf), expandable))
                buf = []
                expandable = False
                started = False
        elif char == "\\" and index + 1 < len(segment) and segment[index + 1] in " \t":
            expandable = True
            started = True
            buf.append(segment[index + 1])
            index += 1
        else:
            started = True
            expandable = True
            buf.append(char)
        index += 1
    if quote is not None:
        raise Unresolved("unterminated quote")
    if started:
        tokens.append(Token("".join(buf), expandable))
    return tokens


def _fill_env(text: str) -> str:
    return _ENV.sub(
        lambda match: f"__ENV_{(match.group(1) or match.group(2)).upper()}__",
        text)


def _literal_assignment(raw: str) -> tuple[str, bool] | None:
    raw = raw.strip()
    if not raw:
        return None
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        inner = raw[1:-1].replace(raw[0] * 2, raw[0])
        return inner, raw[0] == '"'
    if any(char in raw for char in " \t;|&"):
        return None
    return raw, True


def _assignments(segments: list[str]) -> dict[str, tuple[str, bool]]:
    out: dict[str, tuple[str, bool]] = {}
    for segment in segments:
        match = _ASSIGN.match(segment)
        if match is None:
            continue
        name = match.group(1) or match.group(2)
        value = _literal_assignment(match.group(3))
        if value is not None:
            out[name] = value
    return out


def _lookup_variable(
    name: str, variables: dict[str, tuple[str, bool]],
) -> tuple[str, bool] | None:
    if name in variables:
        return variables[name]
    folded = name.casefold()
    for key, value in variables.items():
        if key.casefold() == folded:
            return value
    return None


def _resolve_variable(
    name: str,
    variables: dict[str, tuple[str, bool]],
    stack: frozenset[str],
) -> str:
    if name in stack:
        raise Unresolved("variable cycle")
    found = _lookup_variable(name, variables)
    if found is None:
        raise Unresolved(f"unknown variable {name}")
    value, expandable = found
    if not expandable:
        if "$" in value:
            raise Unresolved("literal variable")
        return value
    return _substitute(value, variables, stack | {name})


def _substitute(
    text: str,
    variables: dict[str, tuple[str, bool]],
    stack: frozenset[str] = frozenset(),
) -> str:
    text = _fill_env(text)
    text = _VAR.sub(
        lambda match: _resolve_variable(
            match.group(1) or match.group(2), variables, stack),
        text)
    if "$" in text:
        raise Unresolved("unexpanded variable")
    return text


def _expand_token(token: Token, variables: dict[str, tuple[str, bool]]) -> str:
    if not token.expandable:
        if "$" in token.text:
            raise Unresolved("literal variable")
        return token.text
    return _substitute(token.text, variables)


def _platform_for(path: str, platform: str | None) -> str:
    if isinstance(platform, str) and platform:
        value = platform.casefold()
        if "win" in value:
            return "windows"
        if any(name in value for name in ("posix", "linux", "unix", "mac", "darwin")):
            return "posix"
    if (re.match(r"^[A-Za-z]:[\\/]", path) or path.startswith("\\\\")
            or "\\" in path):
        return "windows"
    return "posix"


def norm_path(path: str, platform: str | None = None, cwd: str | None = None) -> str:
    """A comparable path key, or :class:`Unresolved` when it cannot be proven."""
    text = str(path or "").strip()
    if not text:
        raise Unresolved("empty path")
    if text.startswith("~"):
        raise Unresolved("home path")
    plat = _platform_for(text, platform)
    text = text.replace("\\", "/")
    if text.startswith("__ENV_"):
        root = "C:/__ENVROOT__/" if plat == "windows" else "/__ENVROOT__/"
        text = root + text
    if text.endswith("/"):
        raise Unresolved("directory-like path")
    if _GLOB_CHARS.search(text):
        raise Unresolved("glob path")
    if "$" in text or "%" in text:
        raise Unresolved("unexpanded variable")
    absolute = text.startswith("/") or re.match(r"^[A-Za-z]:/", text)
    if not absolute:
        base = str(cwd or "").strip().replace("\\", "/").rstrip("/")
        if not base:
            raise Unresolved("relative path")
        if not (base.startswith("/") or re.match(r"^[A-Za-z]:/", base)):
            raise Unresolved("relative cwd")
        text = base + "/" + text
    normalized = posixpath.normpath(text)
    if normalized in {".", ".."} or normalized.endswith("/"):
        raise Unresolved("directory-like path")
    if normalized.rsplit("/", 1)[-1] in {"", ".", ".."}:
        raise Unresolved("directory-like path")
    return normalized.casefold() if plat == "windows" else normalized


def _base_name(head: str) -> str:
    base = posixpath.basename(head.replace("\\", "/")).casefold()
    for suffix in (".exe", ".cmd", ".bat", ".ps1", ".sh"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def _head_token(tokens: list[Token]) -> Token | None:
    index = 0
    while index < len(tokens) and tokens[index].text.casefold() in {
            "command", "&", "sudo", "env"}:
        index += 1
    return tokens[index] if index < len(tokens) else None


def _strip_prefix(tokens: list[Token]) -> list[Token]:
    index = 0
    while index < len(tokens) and tokens[index].text.casefold() in {
            "command", "&", "sudo", "env"}:
        index += 1
    return tokens[index:]


def _parse_copy_tokens(
    tokens: list[Token],
    tool: str,
    platform: str | None,
    cwd: str | None,
    variables: dict[str, tuple[str, bool]],
) -> CopyOp:
    named: dict[str, Token] = {}
    positional: list[Token] = []
    end_options = False
    index = 1
    while index < len(tokens):
        token = tokens[index]
        low = token.text.casefold()
        if low == "--":
            end_options = True
            index += 1
            continue
        if not end_options and low in _NAMED_PATH_FLAGS:
            if index + 1 >= len(tokens):
                raise Unresolved("missing named value")
            named[low] = tokens[index + 1]
            index += 2
            continue
        if not end_options and low.startswith("-") and ":" in token.text:
            key, value = token.text.split(":", 1)
            if key.casefold() in _NAMED_PATH_FLAGS:
                named[key.casefold()] = Token(value, token.expandable)
                index += 1
                continue
        if not end_options and token.text.startswith("-"):
            if low in _UNSAFE_FLAGS:
                raise Unresolved("unsafe option")
            benign = (_COPY_ITEM_BENIGN_FLAGS if tool == "copy-item"
                      else _CP_BENIGN_FLAGS)
            if low not in benign:
                raise Unresolved("unknown option")
            index += 1
            continue
        positional.append(token)
        index += 1
    if tool == "copy-item":
        src_token = named.get("-path") or named.get("-literalpath") or named.get("-filepath")
        dst_token = named.get("-destination") or named.get("-target")
        if src_token is None or dst_token is None:
            if len(positional) != 2 or named:
                raise Unresolved("positional/named mix")
            src_token, dst_token = positional
        elif positional:
            raise Unresolved("positional/named mix")
    else:
        if named:
            raise Unresolved("named arguments on cp")
        if len(positional) != 2:
            raise Unresolved("positional count")
        src_token, dst_token = positional
    src = norm_path(_expand_token(src_token, variables), platform, cwd)
    dst = norm_path(_expand_token(dst_token, variables), platform, cwd)
    if src == dst:
        raise Unresolved("same path")
    return CopyOp(src, dst, tool, "named" if named else "positional")


def _write_paths(
    tokens: list[Token],
    variables: dict[str, tuple[str, bool]],
    platform: str | None,
    cwd: str | None,
) -> set[str]:
    """Every resolved path-like operand of a write command."""
    head = tokens[0].text.casefold()
    values: list[Token] = []
    for index, token in enumerate(tokens[1:], start=1):
        low = token.text.casefold()
        if low in _NAMED_PATH_FLAGS:
            if index + 1 < len(tokens):
                values.append(tokens[index + 1])
            continue
        if token.text.startswith("-"):
            continue
        values.append(token)
    if head in {"mv", "move", "move-item", "rename-item", "cp", "copy",
                "copy-item", "ln", "link"}:
        # Both ends of a move/rename/link are state; a copy's source is read
        # only, so its source is not a write.
        if head in {"mv", "move", "move-item", "rename-item", "ln", "link"}:
            wanted = values
        else:
            named_dst = [tokens[i + 1] for i, token in enumerate(tokens[1:], 1)
                         if token.text.casefold() in {"-destination", "-target"}
                         and i + 1 < len(tokens)]
            wanted = named_dst or values[-1:]
    else:
        wanted = values
    out: set[str] = set()
    for token in wanted:
        try:
            out.add(norm_path(_expand_token(token, variables), platform, cwd))
        except Unresolved:
            continue
    return out


def _render_outputs(
    tokens: list[Token],
    variables: dict[str, tuple[str, bool]],
    platform: str | None,
    cwd: str | None,
) -> set[str]:
    out: set[str] = set()
    for index, token in enumerate(tokens):
        if token.text.casefold() in {"-o", "--output", "-out"} and index + 1 < len(tokens):
            try:
                out.add(norm_path(
                    _expand_token(tokens[index + 1], variables), platform, cwd))
            except Unresolved:
                continue
    return out


def _python_write_paths(
    segment: str, variables: dict[str, tuple[str, bool]],
    platform: str | None, cwd: str | None,
) -> set[str]:
    literals = {match.group(1): match.group(3)
                for match in _PY_ASSIGN.finditer(segment)}
    out: set[str] = set()
    for match in _PY_OPEN_WRITE.finditer(segment):
        name, literal = match.group(1), match.group(3)
        raw = literal if literal is not None else literals.get(name)
        if not raw:
            continue
        try:
            out.add(norm_path(_substitute(raw, variables), platform, cwd))
        except Unresolved:
            continue
    for match in _PY_DUMP.finditer(segment):
        try:
            out.add(norm_path(_substitute(match.group(2), variables), platform, cwd))
        except Unresolved:
            continue
    return out


def _redirect_targets(tokens: list[Token]) -> list[Token]:
    """Output-redirect operands, quote-aware; ``2>&1`` is not a write."""
    out: list[Token] = []
    for index, token in enumerate(tokens):
        match = _REDIRECT_TOKEN.match(token.text)
        if match is None:
            continue
        rest = match.group("rest")
        if rest.startswith("&"):
            continue
        if rest:
            out.append(Token(rest, token.expandable))
        elif index + 1 < len(tokens):
            out.append(tokens[index + 1])
    return out


def _classify(
    segment: str,
    tokens: list[Token],
    variables: dict[str, tuple[str, bool]],
    platform: str | None,
    cwd: str | None,
) -> tuple[str, set[str], str]:
    """``(kind, paths, head)`` for one non-copy segment.

    ``kind`` is ``skip``, ``readonly``, ``render``, ``action``, ``write`` or
    ``unknown``.  ``unknown`` means the segment cannot be shown harmless.
    """
    stripped = _strip_prefix(tokens)
    if not stripped:
        return "skip", set(), ""
    if _ASSIGN.match(segment) is not None:
        return "skip", set(), ""
    head = stripped[0].text
    low = head.casefold()
    base = _base_name(low)
    redirects = _redirect_targets(stripped)
    redirect_paths: set[str] = set()
    for token in redirects:
        try:
            redirect_paths.add(
                norm_path(_expand_token(token, variables), platform, cwd))
        except Unresolved:
            redirect_paths.add("")
    if "" in redirect_paths:
        return "unknown", set(), head
    if low in READONLY_HEADS or base in READONLY_HEADS:
        if redirect_paths:
            return "write", redirect_paths, head
        return "readonly", set(), head
    if low in ACTION_HEADS or base in ACTION_HEADS:
        return "action", set(), head
    if low in RENDER_HEADS or base in RENDER_HEADS:
        outputs = _render_outputs(stripped, variables, platform, cwd)
        if not outputs:
            return "unknown", set(), head
        return "render", outputs | redirect_paths, head
    if low in WRITE_HEADS or base in WRITE_HEADS:
        paths = _write_paths(stripped, variables, platform, cwd)
        return "write", paths | redirect_paths, head
    if low in _PY_EVAL_HEADS:
        paths = _python_write_paths(segment, variables, platform, cwd)
        if not paths:
            return "unknown", set(), head
        return "write", paths | redirect_paths, head
    return "unknown", set(), head


def parse_command(
    command: str, platform: str | None = None, cwd: str | None = None,
) -> ParsedCommand:
    """Parse one recorded command for copy operations and write effects.

    Raises :class:`Unresolved` when a copy head is present but its operands
    (or an option) cannot be proven.  A command without a copy head is still
    parsed for its write/action effects; unrecognised segments are listed in
    ``unknown``.
    """
    parsed = ParsedCommand()
    text = strip_heredoc_bodies(command or "")
    segments = split_segments(text)
    token_lists = [tokenize(segment) for segment in segments]
    variables = _assignments(segments)
    copy_indices: list[int] = []
    for index, tokens in enumerate(token_lists):
        head = _head_token(tokens)
        if head is None:
            continue
        low = head.text.casefold()
        if low in COPY_HEADS or low in UNSUPPORTED_COPY_HEADS:
            copy_indices.append(index)
    parsed.has_copy_head = bool(copy_indices)
    for index in copy_indices:
        tokens = _strip_prefix(token_lists[index])
        low = tokens[0].text.casefold()
        if low not in COPY_HEADS:
            parsed.unsupported.append(low)
            continue
        tool = "copy-item" if low in {"copy-item", "cpi"} else low
        parsed.copies.append(
            _parse_copy_tokens(tokens, tool, platform, cwd, variables))
    first_copy = min(copy_indices) if copy_indices else None
    for index, tokens in enumerate(token_lists):
        if index in copy_indices:
            continue
        kind, paths, head = _classify(
            segments[index], tokens, variables, platform, cwd)
        if kind in {"skip", "readonly"}:
            continue
        before = first_copy is not None and index < first_copy
        if kind == "render":
            (parsed.pre_writes if before else parsed.post_writes).update(paths)
        elif kind == "action":
            parsed.actions.append(head)
        elif kind == "write":
            (parsed.pre_writes if before else parsed.post_writes).update(paths)
        else:
            parsed.unknown.append(head or "?")
    return parsed


# ---------------------------------------------------------------------------
# Graph detector
# ---------------------------------------------------------------------------

_B1_MERE_CONTINUATION = re.compile(
    r"^(?:继续|接著|接着|繼續|continue|go\s+on|keep\s+going|proceed|"
    r"ok(?:ay)?|k|yes|yep|yeah|sure|好|可以|行|嗯|对)[\s.!。！？,，~]*$",
    re.IGNORECASE,
)
_B1_SUBSTANTIVE_CHARS = 12


def _substantive_user_turn(
    messages: list[tuple[float, str]], start: float, end: float,
) -> bool:
    """A human turn between the copies that asks for or reports something.

    A bare continuation ("继续", "continue", "ok") is not a new requirement;
    anything longer than 12 characters, or any other word, is treated as
    substantive (conservative).
    """
    for when, text in messages:
        if not (start <= when <= end):
            continue
        stripped = (text or "").strip()
        if not stripped:
            continue
        if (len(stripped) <= _B1_SUBSTANTIVE_CHARS
                and _B1_MERE_CONTINUATION.match(stripped)):
            continue
        return True
    return False


@dataclass
class _Call:
    node: object
    unit: str
    session: str
    when: float
    command: str
    platform: str | None
    cwd: str | None
    parsed: ParsedCommand | None
    parse_error: bool


def _call_command(node) -> str:
    from src.engine.detection.redundancy import structural_facts as sf

    params = sf._d1_params(node)
    return sf._d1_command(params) or ""


def _parsed_calls(graph, idx) -> tuple[dict[str, _Call], list[_Call]]:
    """Parse every tool execution once per graph."""
    from src.engine.detection.redundancy import structural_facts as sf

    def build():
        by_id: dict[str, _Call] = {}
        ordered: list[_Call] = []
        for node in sorted(
                idx.nodes_of_kind("tool_execution"),
                key=lambda item: (item.when_start or 0.0, item.node_id)):
            keys = node.entity_keys or {}
            command = _call_command(node)
            platform = keys.get("path_platform") or keys.get("platform")
            cwd = keys.get("resolved_cwd") or keys.get("cwd") or None
            parsed = None
            parse_error = False
            if command.strip():
                try:
                    parsed = parse_command(
                        command, platform if isinstance(platform, str) else None,
                        cwd if isinstance(cwd, str) and cwd else None)
                except Unresolved:
                    parse_error = True
            call = _Call(
                node=node,
                unit=str(keys.get("call_id") or ""),
                session=str(node.session_id or ""),
                when=float(node.when_start or 0.0),
                command=command,
                platform=platform if isinstance(platform, str) else None,
                cwd=cwd if isinstance(cwd, str) and cwd else None,
                parsed=parsed,
                parse_error=parse_error,
            )
            by_id[node.node_id] = call
            ordered.append(call)
        return by_id, ordered

    return idx.memo("b1-repeat-copy-calls", build)


def _copy_ops(call: _Call) -> list[CopyOp]:
    if call.parsed is None or call.parse_error or call.parsed.unsupported:
        return []
    return call.parsed.copies


def _command_clean(call: _Call) -> bool:
    parsed = call.parsed
    return (parsed is not None and not call.parse_error
            and not parsed.actions and not parsed.unknown
            and not parsed.unsupported)


def _touches(paths: set[str], first: str, second: str) -> bool:
    from src.engine.detection.redundancy import structural_facts as sf

    return any(sf._d1_same_file(path, first) or sf._d1_same_file(path, second)
               for path in paths)


def _names_copy_path(
    command: str,
    platform: str | None,
    cwd: str | None,
    paths: tuple[str, str],
) -> bool:
    """Whether the command text names either copy path.

    The definition's invalidating events count "a command that names the
    source" next to an explicit write; an unknown effect is not itself an
    invalidation.  Both the literal path text and quote-aware operands (with
    local variable expansion) are checked.  A parent directory, or a path
    inside a named directory, also counts as naming the file.
    """
    paths = tuple(path for path in paths if path)
    if not paths:
        return False
    text = str(command or "").replace("\\", "/")
    windows = ((isinstance(platform, str) and "win" in platform.casefold())
               or any(re.match(r"^[a-z]:/", path) for path in paths))
    haystack = text.casefold() if windows else text
    for path in paths:
        start = 0
        while True:
            index = haystack.find(path, start)
            if index < 0:
                break
            following = haystack[index + len(path):index + len(path) + 1]
            if not following or not _PATH_NAME_CHAR.match(following):
                return True
            start = index + 1
    segments = split_segments(strip_heredoc_bodies(command or ""))
    variables = _assignments(segments)
    for segment in segments:
        try:
            tokens = tokenize(segment)
        except Unresolved:
            continue
        for token in tokens:
            try:
                value = norm_path(
                    _expand_token(token, variables), platform, cwd)
            except Unresolved:
                continue
            for path in paths:
                if (value == path
                        or value.startswith(path.rstrip("/") + "/")
                        or path.startswith(value.rstrip("/") + "/")):
                    return True
    return False


def _background_span_clear(
    call: _Call | None,
    parsed: ParsedCommand | None,
    change: str,
    written: set[str],
    src: str,
    dst: str,
    first_when: float,
    second_when: float,
    results: list,
) -> bool:
    """Whether a detached task covering the whole window may be set aside.

    "Not observed to finish" does not prove that the source and target stayed
    stable.  The task is admissible only when the record shows no change
    between the copies and no write to either path: a result observed inside
    the window is a visible state change, a failed result is new information,
    and a command that writes or names either path invalidates the second
    copy.  An unknown effect that names neither path stays admissible:
    definition line 3 says an unknown effect is not itself an invalidation.
    """
    from src.engine.detection.redundancy import structural_facts as sf

    for result in results:
        if result.status == "failed":
            return False
        when = result.when_start
        if when is not None and first_when < when < second_when:
            return False
    if change == "none":
        return True
    if parsed is not None:
        for op in parsed.copies:
            if (sf._d1_same_file(op.src, src) or sf._d1_same_file(op.src, dst)
                    or sf._d1_same_file(op.dst, src)
                    or sf._d1_same_file(op.dst, dst)):
                return False
        if _touches(parsed.pre_writes | parsed.post_writes, src, dst):
            return False
    if change == "files":
        if not written or _touches(written, src, dst):
            return False
        return (call is not None and parsed is not None
                and not call.parse_error and not parsed.unknown
                and not parsed.actions and not parsed.unsupported)
    if call is None:
        return True
    return not _names_copy_path(
        call.command, call.platform, call.cwd, (src, dst))


def _window_clear(
    graph, idx, first: _Call, second: _Call, src: str, dst: str,
    by_id: dict[str, _Call], ordered: list[_Call], lifecycles,
) -> bool:
    """No call between the two copies could have changed ``src`` or ``dst``.

    Every overlapping call must be provably non-modifying: a recorded
    read/bookkeeping, a known write to another file, or a fully parsed command
    whose copies/writes avoid both paths and whose every segment is
    recognised.  A failed result in the window also abstains (a failure is new
    information and B.1 requires none).  Calls from any session in the same
    trace are considered: a subagent's write still changes the file.
    """
    from src.engine.detection.redundancy import structural_facts as sf

    own = {first.node.node_id, second.node.node_id}
    for node in idx.nodes_of_kind("tool_execution"):
        if node.node_id in own:
            continue
        if node.when_start is None:
            continue
        keys = node.entity_keys or {}
        ended = sf._d3_end(node, lifecycles)
        if not (node.when_start < second.when and ended > first.when):
            continue
        results = idx.results_for(node)
        if any(result.status == "failed" for result in results):
            return False
        change, written = sf._call_change_effect(node)
        call = by_id.get(node.node_id)
        parsed = call.parsed if call is not None else None
        # A detached background task launched before the first copy and not
        # observed to finish inside the window is not by itself an intervening
        # action, but "not finished" does not prove the files stayed stable:
        # it is set aside only when the record proves it did not write either
        # path and shows no observed change between the copies.
        if (keys.get("call_background") == "true"
                and node.when_start <= first.when and ended > second.when):
            if not _background_span_clear(
                    call, parsed, change, written, src, dst,
                    first.when, second.when, results):
                return False
            continue
        if change == "none":
            continue
        if parsed is not None:
            for op in parsed.copies:
                if (sf._d1_same_file(op.src, src) or sf._d1_same_file(op.src, dst)
                        or sf._d1_same_file(op.dst, src)
                        or sf._d1_same_file(op.dst, dst)):
                    return False
            if _touches(parsed.pre_writes | parsed.post_writes, src, dst):
                return False
        if change == "files":
            if not written or _touches(written, src, dst):
                return False
            if parsed is None or call.parse_error or parsed.unknown \
                    or parsed.actions or parsed.unsupported:
                return False
            continue
        # Unknown change effect: the command itself must be fully understood
        # and must not name a write to either path.
        if call is None or call.parse_error or parsed is None:
            return False
        if parsed.unknown or parsed.actions or parsed.unsupported:
            return False
    return True


def repeat_copy_noops(
    graph, *, idx=None,
) -> dict:
    """`node_id -> RedundancyVerdict` for a second no-op copy (B.1)."""
    from src.engine.detection.redundancy import structural_facts as sf
    from src.engine.detection.redundancy import kinds

    if idx is None:
        idx = sf.GraphIndex(graph)
    by_id, ordered = _parsed_calls(graph, idx)
    copies = [call for call in ordered
              if call.parsed is not None and len(_copy_ops(call)) == 1
              and sf._has_evidence_protocol(call.node)]
    if not copies:
        return {}
    lifecycles = idx.lifecycles()
    messages = sf._d1_user_messages(idx, ignore_harness_reminders=True)
    facts: dict = {}
    for second in copies:
        op = _copy_ops(second)[0]
        for first in reversed(copies):
            if first is second or first.when >= second.when:
                continue
            if first.session != second.session:
                continue
            first_op = _copy_ops(first)[0]
            if first_op.src != op.src or first_op.dst != op.dst:
                continue
            if not _command_clean(first) or not _command_clean(second):
                continue
            if first.parsed.post_writes and _touches(
                    first.parsed.post_writes, op.src, op.dst):
                continue
            if _touches(second.parsed.pre_writes | second.parsed.post_writes,
                        op.src, op.dst):
                continue
            if not sf._b1_call_succeeded(
                    first.node, lifecycles, before=second.when):
                continue
            if not sf._b1_call_succeeded(second.node, lifecycles):
                continue
            if _substantive_user_turn(messages, first.when, second.when):
                continue
            if not _window_clear(
                    graph, idx, first, second, op.src, op.dst, by_id, ordered,
                    lifecycles):
                continue
            facts[second.node.node_id] = sf.RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[second.node.node_id],
                category="idle_loop", kind=kinds.NOOP_WRITE,
                rationale=(
                    "structural: noop_write — second successful copy of the "
                    "same source onto the same target; neither path changed "
                    "between the two copies and no substantive user turn or "
                    "failed call intervenes"),
            )
            break
    return facts
