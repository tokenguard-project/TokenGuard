"""Shared tool action identity rules for two runtime roles.

This module serves both product-side cleanup and termination decisions and
evaluation-side killer-chain action observation.  The two worktrees deploy
one content-identical copy of this module; any change to either copy must be
synchronized with the other.  There must be exactly one copy of these rules.

See Plan 11 section 3 for the locked specification.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

from src.engine.semantics.tools import _IN_PROCESS_TOOLS

# ---------------------------------------------------------------------------
# Execution mode
# ---------------------------------------------------------------------------

ExecutionMode = Literal["external", "in_process", "remote", "unknown"]

_EXTERNAL_TOOLS: frozenset[str] = frozenset({"Bash", "WorkspaceBash"})
_REMOTE_TOOLS: frozenset[str] = frozenset({"llm_request", "model_call", "api_request"})
_SUPERVISED_EXECUTE_TOOL = "mcp__q_cleanup__supervised_execute"

# Shell wrappers whose argv[0] matches one of these names (case-insensitive
# prefix).  The inner script is then the wrapper's last argument.
_WRAPPER_NAMES: frozenset[str] = frozenset(
    {"bash", "sh", "zsh", "dash", "cmd", "cmd.exe", "powershell", "pwsh"}
)

# ---------------------------------------------------------------------------
# Core data type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolActionIdentity:
    """Immutable identity of a tool action extracted from OTel attributes.

    *tool_name* is the canonical tool name (e.g. ``"Bash"``, ``"Edit"``).
    *execution_mode* classifies where the action runs.
    *command* is the canonical command text, or ``None``.
    *action_identity* is a versioned SHA-256 digest of the tool+command,
    or ``None`` when no command is available.
    *tool_input_hash* is a versioned SHA-256 digest of canonical commandless
    tool input, or ``None`` when no usable input is available.
    *core_action_identity* is a v4 digest used only to decide which earlier
    failed action counts as the same action; it never participates in process
    matching or kill targeting.
    *outcome_masked* is True when the command ends in a ``; echo …`` suffix that
    makes the shell exit status echo's own, so a reported success says nothing
    about the command itself.
    """

    tool_name: str
    execution_mode: ExecutionMode
    command: str | None
    action_identity: str | None
    core_action_identity: str | None = None
    outcome_masked: bool = False
    tool_input_hash: str | None = None


# ---------------------------------------------------------------------------
# Command canonicalization
# ---------------------------------------------------------------------------


def canonical_command_text(command: str) -> str:
    """Normalise *command* in ways that never change its semantics.

    Only: strip leading/trailing whitespace, normalise CRLF→LF, remove NUL.
    Does **not** delete ``cd … &&`` prefixes or rearrange whitespace.
    """
    text = command.strip()
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")
    return text


def _last_shell_separator(text: str) -> tuple[str, int] | None:
    """Return the last ``;`` or ``&&`` outside quotes as ``(separator, index)``."""
    quote: str | None = None
    last: tuple[str, int] | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote is not None:
            if ch == quote:
                quote = None
            i += 1
        elif ch in "\"'":
            quote = ch
            i += 1
        elif ch == ";":
            last = (";", i)
            i += 1
        elif ch == "&" and text.startswith("&&", i):
            last = ("&&", i)
            i += 2
        else:
            i += 1
    return last


def _is_echo_statement(segment: str) -> bool:
    """True when *segment* is a lone ``echo <ARG>`` statement with no side effects."""
    segment = segment.strip()
    if not segment.startswith("echo"):
        return False
    rest = segment[len("echo"):]
    if rest and not rest[0].isspace():
        return False
    arg = rest.strip()
    if any(ch in arg for ch in ";&|<>`"):
        return False
    if "$(" in arg:
        return False
    if arg.count('"') % 2 or arg.count("'") % 2:
        return False
    return True


def _strip_echo_suffix(text: str) -> tuple[str, str] | None:
    """D2: remove a trailing ``echo <ARG>`` statement joined by ``;`` or ``&&``.

    Returns ``(head, sep)`` where *sep* is the joining separator, so callers
    can tell a ``;``-joined echo (which masks the head's exit status) from an
    ``&&``-joined one (which does not).
    """
    found = _last_shell_separator(text)
    if found is None:
        return None
    sep, index = found
    head = text[:index]
    tail = text[index + len(sep):]
    segment = tail.strip()
    if not _is_echo_statement(segment):
        return None
    return head, sep


_TRAILING_REDIRECT_RE = re.compile(r"\s(?:\d?>>?|&>)\s*[^\s>|&;]+$")


def _strip_trailing_redirect(text: str) -> str | None:
    """Remove a trailing redirect token preceded by whitespace.

    Tries, in order: a bare ``2>&1``, a bare ``1>&2``, then a file redirect
    (``> out.txt``, ``2> err.txt``, ``&>log.txt``, ``>> a.log``).  Only strips
    a redirect at the very end and only when it is preceded by whitespace.
    """
    if text.endswith("2>&1"):
        if text == "2>&1":
            return ""
        if text[-5].isspace():
            return text[:-5]
    if text.endswith("1>&2"):
        if text == "1>&2":
            return ""
        if text[-5].isspace():
            return text[:-5]
    match = _TRAILING_REDIRECT_RE.search(text)
    if match is None:
        return None
    if "`" in match.group(0) or "$(" in match.group(0):
        return None
    stripped = text[:match.start()]
    if not stripped.strip():
        return None
    return stripped


def _quote_scan_step(
    text: str, index: int, quote: str | None
) -> tuple[int, str | None, bool]:
    """Advance one lexical step, tracking quotes and backslash escapes.

    Returns ``(next_index, next_quote, active)``.  *active* is True only for a
    character that can act as shell syntax: outside quotes, not a quote mark,
    and not consumed by an escape.

    Escaping follows the shell: outside quotes a backslash escapes whatever
    follows; inside double quotes it escapes only ``"`` and itself; inside
    single quotes nothing is escaped.  Reading ``\\"`` as a closing quote is
    what once let a separator inside a string leak out and merge two different
    commands, so all three scanners share this one step.
    """
    ch = text[index]
    if quote == "'":
        return index + 1, (None if ch == "'" else quote), False
    if quote == '"':
        if ch == "\\" and index + 1 < len(text) and text[index + 1] in '"\\':
            return index + 2, quote, False
        return index + 1, (None if ch == '"' else quote), False
    if ch == "\\":
        return min(index + 2, len(text)), quote, False
    if ch in "\"'":
        return index + 1, ch, False
    return index + 1, quote, True


def _shell_words(text: str) -> list[tuple[str, int, int]]:
    """Return ``(word, start, end)`` for every whitespace-delimited word outside quotes.

    Quoted regions are skipped entirely, so a ``done`` inside a string never
    reads as the shell keyword.
    """
    words: list[tuple[str, int, int]] = []
    quote: str | None = None
    start: int | None = None
    index = 0
    while index < len(text):
        ch = text[index]
        step, next_quote, active = _quote_scan_step(text, index, quote)
        if (active and (ch.isspace() or ch == ";")) or (
            quote is None and next_quote is not None
        ):
            if start is not None:
                words.append((text[start:index], start, index))
                start = None
        elif start is None and quote is None and next_quote is None:
            start = index
        quote = next_quote
        index = step
    if start is not None:
        words.append((text[start:], start, len(text)))
    return words


def _body_has_bad_operator(body: str) -> bool:
    """True when *body* holds a shell construct this reduction can't prove
    equivalent: backticks, command substitution, parentheses, braces, a
    pipeline, or a bare ``&`` (an ``&&`` or a ``2>&1``-style ``&`` is fine)."""
    quote: str | None = None
    index = 0
    while index < len(body):
        ch = body[index]
        step, next_quote, active = _quote_scan_step(body, index, quote)
        if active:
            if ch in "`(){}|":
                return True
            if ch == "&":
                if body.startswith("&&", index):
                    step = index + 2
                elif not (index > 0 and body[index - 1] == ">"):
                    return True
        quote = next_quote
        index = step
    return False


def _split_loop_statements(body: str) -> list[tuple[str, str]]:
    """Split *body* on ``;``/``&&`` outside quotes into ``(statement, sep)``.

    *sep* is the separator that preceded the statement (``""`` for the first
    one), so a trailing echo's ``;`` join can be told from an ``&&`` join.
    """
    statements: list[tuple[str, str]] = []
    sep = ""
    quote: str | None = None
    start = 0
    index = 0
    while index < len(body):
        ch = body[index]
        step, next_quote, active = _quote_scan_step(body, index, quote)
        if active and ch == ";":
            segment = body[start:index].strip()
            if segment:
                statements.append((segment, sep))
            sep = ";"
            start = index + 1
            step = index + 1
        elif active and ch == "&" and body.startswith("&&", index):
            segment = body[start:index].strip()
            if segment:
                statements.append((segment, sep))
            sep = "&&"
            start = index + 2
            step = index + 2
        quote = next_quote
        index = step
    segment = body[start:].strip()
    if segment:
        statements.append((segment, sep))
    return statements


def _unwrap_single_statement_loop(text: str) -> tuple[str, bool] | None:
    """Replace a ``for``/``while``/``until`` loop with the single statement it runs.

    Returns ``(rewritten_text, masked)``, or ``None`` when the loop is not one
    this reduction can prove equivalent -- nested loops, command substitution,
    pipelines, background jobs, or a body that does more than run one command
    and echo about it.
    """
    words = _shell_words(text)
    do_words = [word for word in words if word[0] == "do"]
    done_words = [word for word in words if word[0] == "done"]
    keyword_words = [word for word in words if word[0] in ("for", "while", "until")]
    if len(do_words) != 1 or len(done_words) != 1 or len(keyword_words) != 1:
        return None
    kw_start = keyword_words[0][1]
    do_start, do_end = do_words[0][1], do_words[0][2]
    done_start, done_end = done_words[0][1], done_words[0][2]
    if not (kw_start < do_start < done_start):
        return None

    header = text[kw_start:do_start]
    if "`" in header or "$(" in header:
        return None

    body = text[do_end:done_start].strip()
    body = body.rstrip(";").strip()
    if not body:
        return None

    if _body_has_bad_operator(body):
        return None

    statements = _split_loop_statements(body)
    if not statements:
        return None

    last_statement, last_sep = statements[-1]
    masked = _is_echo_statement(last_statement) and last_sep == ";"

    kept_statements = [
        statement for statement, _ in statements if not _is_echo_statement(statement)
    ]
    if len(kept_statements) != 1:
        return None

    result = (text[:kw_start] + kept_statements[0] + text[done_end:]).strip()
    if not result or result.endswith(("|", "&", ";")):
        return None
    return result, masked


def _core_canonical_text_and_masked(command: str) -> tuple[str, bool]:
    """Run the core-identity fixpoint loop, reporting whether any ``; echo``
    suffix was consumed (see :func:`command_outcome_masked`).

    Shares the exact stripping loop and fail-closed exit conditions of
    :func:`core_canonical_command_text` so the two never drift.  Also unwraps
    a ``for``/``while``/``until`` loop whose body runs a single statement back
    into that statement.
    """
    text = canonical_command_text(command)
    result = text
    masked = False
    unwrapped = _unwrap_single_statement_loop(result)
    if unwrapped is not None:
        result, masked = unwrapped
    while True:
        echo = _strip_echo_suffix(result)
        stripped = None
        if echo is not None:
            head, sep = echo
            stripped = head
            if sep == ";":
                masked = True
        if stripped is None:
            stripped = _strip_trailing_redirect(result)
        if stripped is None:
            break
        stripped = stripped.strip()
        if not stripped or stripped.endswith(("|", "&", ";")):
            return text, False
        result = stripped
    return result, masked


def core_canonical_command_text(command: str) -> str:
    """Reduce *command* to its core identity for failure-repetition pairing.

    Applies :func:`canonical_command_text` first, then repeatedly strips
    trailing observational shells (a final ``echo <ARG>`` after ``;``/``&&``
    and a trailing bare ``2>&1``) until a fixpoint.  Also unwraps a
    ``for``/``while``/``until`` loop whose body runs a single statement back
    into that statement.  Fail-closed: if stripping would leave an empty
    command or one ending in a dangling ``|``/``&``/``;``, the v2 canonical
    text is returned unchanged.
    """
    core_text, _ = _core_canonical_text_and_masked(command)
    return core_text


def command_outcome_masked(command: str | None) -> bool:
    """True if the shell hides *command*'s exit status behind a trailing echo.

    ``cmd; echo X`` always exits with echo's status, so a success flag reported
    for it says nothing about ``cmd``. ``cmd && echo X`` and ``cmd 2>&1`` both
    preserve the failure, so they do not mask.

    Only claims masking when the identity stripper actually consumed a
    ``;``-joined echo; the fail-closed paths in
    :func:`core_canonical_command_text` claim nothing.
    """
    if command is None:
        return False
    _, masked = _core_canonical_text_and_masked(command)
    return masked


# ---------------------------------------------------------------------------
# Masked exit-status recovery
# ---------------------------------------------------------------------------
#
# ``command_outcome_masked`` reports that a trailing ``; echo …`` displaced the
# shell exit status.  When that echo's argument expands ``$?``, the displaced
# status is not lost -- it is printed verbatim into stdout.  The reader below is
# the inverse of the mask: it reads that value back so a re-run of a proven
# success can be told apart from a legitimate retry after failure.  A mask that
# does not echo ``$?`` (e.g. ``; echo done``) destroys the status and carries no
# value; the reader declines it, leaving the outcome masked.

_EXIT_STATUS_PLACEHOLDER = "\x00"


def _exit_status_attributable(head: str) -> bool:
    """True when ``$?`` after *head* is the status of the command whose identity
    the observation carries.

    ``$?`` holds the status of the *last* command the shell ran, which is not
    always the one being identified:

    * ``probe | od -c`` reports ``od``'s status -- the probe can fail while the
      output consumer succeeds;
    * ``probe || fallback`` reports ``0`` when the fallback rescued a failure;
    * ``probe; ls`` reports ``ls``'s status.

    An ``&&`` chain is the one safe compound: it only reaches ``0`` when every
    element, the identified command included, succeeded.  Anything else is
    refused so a recovered ``0`` can never manufacture a success the identified
    command did not have.
    """
    quote: str | None = None
    i = 0
    while i < len(head):
        ch = head[i]
        if quote is not None:
            if ch == quote:
                quote = None
            i += 1
        elif ch in "\"'":
            quote = ch
            i += 1
        elif ch == ";" or ch == "|":
            return False
        else:
            i += 1
    return True


def _trailing_echo_exit_template(command: str) -> str | None:
    """Return the literal text a trailing ``; echo <ARG>`` prints, with the one
    expandable ``$?`` replaced by :data:`_EXIT_STATUS_PLACEHOLDER`, else ``None``.

    Only a ``;``-joined echo is considered: an ``&&`` join preserves the exit
    status, so nothing was masked.  The head must also make ``$?`` attributable
    to the identified command (see :func:`_exit_status_attributable`).  The
    argument must expand ``$?`` exactly once
    in a context where the shell would expand it -- unquoted or inside double
    quotes, never inside single quotes.  Any other ``$`` expansion, whose value
    cannot be predicted from the command text alone, makes the template
    unrecoverable and returns ``None``.
    """
    found = _last_shell_separator(command)
    if found is None:
        return None
    sep, index = found
    if sep != ";":
        return None
    if not _exit_status_attributable(command[:index]):
        return None
    tail = command[index + len(sep):].strip()
    if not _is_echo_statement(tail):
        return None
    arg = tail[len("echo"):].strip()
    if not arg:
        return None

    literal: list[str] = []
    placeholders = 0
    quote: str | None = None
    i = 0
    n = len(arg)
    while i < n:
        ch = arg[i]
        if quote == "'":
            if ch == "'":
                quote = None
            else:
                literal.append(ch)
            i += 1
        elif quote == '"':
            if ch == '"':
                quote = None
                i += 1
            elif ch == "\\" and i + 1 < n and arg[i + 1] in '"\\$`':
                literal.append(arg[i + 1])
                i += 2
            elif ch == "$":
                if i + 1 < n and arg[i + 1] == "?":
                    literal.append(_EXIT_STATUS_PLACEHOLDER)
                    placeholders += 1
                    i += 2
                else:
                    return None
            else:
                literal.append(ch)
                i += 1
        else:  # unquoted
            if ch in "'\"":
                quote = ch
                i += 1
            elif ch == "\\":
                if i + 1 < n:
                    literal.append(arg[i + 1])
                    i += 2
                else:
                    i += 1
            elif ch == "$":
                if i + 1 < n and arg[i + 1] == "?":
                    literal.append(_EXIT_STATUS_PLACEHOLDER)
                    placeholders += 1
                    i += 2
                else:
                    return None
            else:
                literal.append(ch)
                i += 1

    if quote is not None:
        return None
    if placeholders != 1:
        return None
    return "".join(literal)


def _exit_line_pattern(template: str) -> "re.Pattern[str] | None":
    """Compile a whole-line matcher from *template* whose single placeholder
    stands for the exit-code digits.

    Runs of whitespace in the literal parts are matched loosely (``\\s+``) so the
    shell's word-joining of an unquoted echo argument cannot defeat the match.
    """
    if template.count(_EXIT_STATUS_PLACEHOLDER) != 1:
        return None
    before, after = template.split(_EXIT_STATUS_PLACEHOLDER, 1)

    def _loose(text: str) -> str:
        return r"\s+".join(re.escape(part) for part in re.split(r"\s+", text))

    try:
        return re.compile(f"^{_loose(before)}(\\d{{1,3}}){_loose(after)}$")
    except re.error:
        return None


def recover_masked_exit_code(command: str | None, output: str | None) -> int | None:
    """Recover the exit status a ``; echo "…$?…"`` mask displaced into *output*.

    ``cmd; echo "TAG=$?"`` gives the reported shell exit status echo's own
    (always ``0``), which :func:`command_outcome_masked` flags -- but the *value*
    of ``$?`` (the core command's real exit code) is printed verbatim to stdout.
    This reads that value back from *output*.

    Returns the recovered integer, or ``None`` when the command does not mask via
    a ``$?``-bearing echo (a bare ``; echo done`` destroys the status and carries
    no value) or the printed value cannot be located in *output*.  Purely
    read-only: it never changes an unmasked verdict, so a caller may fold it in
    unconditionally.
    """
    if command is None or output is None:
        return None
    if not command_outcome_masked(command):
        return None
    template = _trailing_echo_exit_template(command)
    if template is None:
        return None
    pattern = _exit_line_pattern(template)
    if pattern is None:
        return None
    recovered: int | None = None
    for line in output.splitlines():
        match = pattern.match(line.strip())
        if match is not None:
            recovered = int(match.group(1))
    return recovered


# ---------------------------------------------------------------------------
# Action identity digest
# ---------------------------------------------------------------------------


def _compute_action_identity(tool_name: str, command: str | None) -> str | None:
    """Return the versioned SHA-256 identity, or ``None``."""
    if command is None:
        return None
    raw = f"v2\x00{tool_name}\x00{canonical_command_text(command)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_core_action_identity(tool_name: str, command: str | None) -> str | None:
    """Return the versioned SHA-256 core identity, or ``None``."""
    if command is None:
        return None
    raw = f"v4\x00{tool_name}\x00{core_canonical_command_text(command)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _canonical_tool_input(value: object) -> str | None:
    """Return deterministic JSON for one OTel tool-input value."""
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            # Some exporters carry a non-JSON scalar as the input.  Encoding
            # that scalar as JSON still gives equal raw inputs equal hashes.
            pass
    if value is None:
        return None
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        return None


def _compute_tool_input_hash(attributes: Mapping[str, object]) -> str | None:
    """Hash canonical input when command identity is unavailable."""
    for source_key in ("tool_parameters", "tool_input"):
        if source_key not in attributes:
            continue
        canonical = _canonical_tool_input(attributes[source_key])
        if canonical is None:
            continue
        raw = f"v1\x00{canonical}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return None


# ---------------------------------------------------------------------------
# Attribute extraction
# ---------------------------------------------------------------------------

# Fields tried in order for the tool name.
_TOOL_NAME_KEYS: tuple[str, ...] = ("tool_name", "gen_ai.tool.name", "tool.name")

# Fields tried in order for the command text (top-level attrs first, then
# keys inside tool_parameters / tool_input JSON payload).
_COMMAND_TOP_KEYS: tuple[str, ...] = ("full_command", "bash_command")
_COMMAND_PAYLOAD_KEYS: tuple[str, ...] = ("full_command", "bash_command", "command")


def _resolve_tool_name(attrs: Mapping[str, object]) -> str:
    for key in _TOOL_NAME_KEYS:
        val = attrs.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _resolve_command(
    attrs: Mapping[str, object],
    *,
    payload_source_keys: tuple[str, ...] = ("tool_parameters", "tool_input"),
) -> str | None:
    # 1. Top-level attrs
    for key in _COMMAND_TOP_KEYS:
        val = attrs.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    # 2. JSON payload keys
    for src_key in payload_source_keys:
        raw = attrs.get(src_key)
        if not isinstance(raw, str):
            continue
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(payload, dict):
            continue
        for cmd_key in _COMMAND_PAYLOAD_KEYS:
            val = payload.get(cmd_key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    return None


def _classify(tool_name: str) -> ExecutionMode:
    if tool_name in _EXTERNAL_TOOLS:
        return "external"
    if tool_name in _IN_PROCESS_TOOLS:
        return "in_process"
    if tool_name in _REMOTE_TOOLS:
        return "remote"
    return "unknown"


def extract_tool_action(attributes: Mapping[str, object]) -> ToolActionIdentity:
    """Extract a :class:`ToolActionIdentity` from OTel span / log attributes.

    Fixed resolution order (see Plan 11 §3.1):

    1. tool_name → gen_ai.tool.name → tool.name
    2. full_command → bash_command → tool_parameters JSON → tool_input
    3. classification by known tool sets
    4. versioned SHA-256 identity (``None`` when command is missing)
    5. core (v4) identity for failure-repetition pairing (``None`` when
       command is missing)
    """
    tool_name = _resolve_tool_name(attributes)
    if tool_name == "mcp_tool":
        # Claude Code's OTel *log* events (tool_decision/tool_result) bucket every
        # MCP tool call under the generic name "mcp_tool" and carry the specific
        # identity in the tool_parameters JSON payload
        # ({"mcp_server_name": ..., "mcp_tool_name": ...}). (The *span* for the
        # same call already uses the specific "mcp__<server>__<tool>" name.)
        # Recover the specific name here so the supervised-execute rewrite below --
        # and downstream classification -- can see it. Any MCP tool that is not the
        # supervised-execute tool keeps its specific mcp__server__tool name and is
        # therefore classified exactly as before.
        params_raw = attributes.get("tool_parameters")
        if isinstance(params_raw, str):
            try:
                params = json.loads(params_raw)
            except (json.JSONDecodeError, TypeError):
                params = None
            if isinstance(params, dict):
                server = params.get("mcp_server_name")
                mcp_tool = params.get("mcp_tool_name")
                if (
                    isinstance(server, str)
                    and server.strip()
                    and isinstance(mcp_tool, str)
                    and mcp_tool.strip()
                ):
                    tool_name = f"mcp__{server.strip()}__{mcp_tool.strip()}"
    if tool_name == _SUPERVISED_EXECUTE_TOOL:
        tool_name = "Bash"
    command = _resolve_command(attributes)
    mode = _classify(tool_name) if tool_name else "unknown"
    identity = _compute_action_identity(tool_name, command)
    tool_input_hash = (
        _compute_tool_input_hash(attributes) if command is None else None
    )
    core_identity = compute_core_action_identity(tool_name, command)
    masked = command_outcome_masked(command)
    return ToolActionIdentity(
        tool_name=tool_name or "unknown",
        execution_mode=mode,
        command=command,
        action_identity=identity,
        tool_input_hash=tool_input_hash,
        core_action_identity=core_identity,
        outcome_masked=masked,
    )


# ---------------------------------------------------------------------------
# Process argv ↔ action matching
# ---------------------------------------------------------------------------


def _executable_basename(value: str) -> str:
    """Return a portable basename for POSIX or Windows argv[0]."""
    import ntpath
    import posixpath

    return ntpath.basename(posixpath.basename(value))


def _executable_key(value: str) -> str:
    basename = _executable_basename(value).casefold()
    return basename[:-4] if basename.endswith(".exe") else basename


def _unwrap_client_eval_preamble(script: str) -> str:
    """Unwrap the real Claude Code client's bash wrapper into its eval payload.

    The real client never runs a Bash tool command directly; it wraps it as
    ``bash -c 'snapshot … && eval <command> && pwd -P >| …'``, so the raw inner
    script never matches the recorded action.  Return only the eval payload
    (single-quote escaping ``'`` → ``'"'"'`` is unescaped).  Anything that does
    not match both triggers (an ``eval '`` plus a client anchor) or is truncated
    before the closing quote is returned unchanged.  Never raises.
    """
    if "eval '" not in script:
        return script
    if "shell-snapshots" not in script.casefold() and "pwd -P >|" not in script:
        return script

    start = script.index("eval '") + len("eval '")
    buffer: list[str] = []
    pos = start
    while pos < len(script):
        if script[pos] != "'":
            buffer.append(script[pos])
            pos += 1
            continue
        if script[pos : pos + 5] == "'" + '"' + "'" + '"' + "'":
            buffer.append("'")
            pos += 5
            continue
        return "".join(buffer).strip()
    # Command line truncated before the closing quote.
    return script


def command_from_process_argv(argv: Sequence[str] | None) -> str | None:
    """Reconstruct the canonical command text from an OS process *argv* list.

    Returns ``None`` when *argv* is empty / ``None`` or a recognised wrapper
    is missing its inner script argument.

    The real Claude Code client wraps every Bash tool command in a snapshot
    preamble and ``eval '…'``; without unwrapping that, the script text can
    never match any live process.
    """
    if not argv:
        return None

    # Extract basename from argv[0] (handles /usr/bin/bash, C:\...\bash.exe, etc.)
    basename = _executable_basename(str(argv[0]))
    # Strip .exe extension on Windows for matching
    base_lower = basename.lower()
    if base_lower.endswith(".exe"):
        base_lower = base_lower[:-4]

    is_wrapper = base_lower in _WRAPPER_NAMES

    if is_wrapper:
        # Find the first flag that introduces a script: -c, /c, -Command, /Command
        script: str | None = None
        i = 1
        while i < len(argv):
            flag = argv[i].lstrip("-/").lower()
            if flag in ("c", "lc", "command"):
                if i + 1 < len(argv):
                    candidate = argv[i + 1]
                    if isinstance(candidate, str) and candidate.strip():
                        script = candidate.strip()
                break
            i += 1

        if script is None:
            return None
        return _unwrap_client_eval_preamble(script)

    # direct execution: join all tokens
    return " ".join(str(a) for a in argv)


def process_matches_action(
    argv: Sequence[str],
    action: ToolActionIdentity,
) -> bool:
    """Return ``True`` when *argv* represents the same command as *action*.

    For recognised shell wrappers (bash -c, cmd /c, powershell -Command, …)
    only the complete inner script is compared after canonicalisation.
    For direct execution the canonicalised full-argv join is compared.

    A single common token (e.g. bare ``python``) is never sufficient.
    """
    if action.command is None:
        return False
    if not argv:
        return False

    proc_command = command_from_process_argv(argv)
    if proc_command is None:
        return False

    process_text = canonical_command_text(proc_command)
    action_text = canonical_command_text(action.command)
    if process_text == action_text:
        return True

    process_executable = str(argv[0])
    if _executable_key(process_executable) in _WRAPPER_NAMES:
        return False
    first_end = next(
        (index for index, char in enumerate(action_text) if char.isspace()),
        len(action_text),
    )
    action_executable = action_text[:first_end]
    if (
        not action_executable
        or action_executable[0] in "\"'"
        or any(separator in action_executable for separator in ("/", "\\", ":"))
        or _executable_key(action_executable) != _executable_key(process_executable)
    ):
        return False
    resolved = action_executable
    if len(argv) > 1:
        resolved += " " + " ".join(str(value) for value in argv[1:])
    return canonical_command_text(resolved) == action_text


# ---------------------------------------------------------------------------
# Effective invocation identity (v5)
# ---------------------------------------------------------------------------

_EFFECTIVE_OUTPUT_CONSUMERS: frozenset[str] = frozenset(
    {
        "od",
        "head",
        "tail",
        "cat",
        "xxd",
        "hexdump",
        "wc",
        "tee",
        "less",
        "more",
        "tr",
        "sed",
        "awk",
        "grep",
        "cut",
        "sort",
        "uniq",
        "strings",
        "base64",
        "jq",
        "column",
        "fold",
        "nl",
    }
)

# Interpreter head -> the script suffixes it can be asked to run.  Normalising
# ``python tools/probe.py`` down to ``tools/probe.py`` is what lets a task
# declare its own query tool as a read-only head: the declaration is matched
# against the *effective* head.  ``node`` needs the same treatment, or a task
# declaring ``typegate.js`` can never match a head that stays ``node``, and the
# command's side effect is left unknown forever.
_EFFECTIVE_INTERPRETER_SCRIPT_SUFFIXES: dict[str, tuple[str, ...]] = {
    "py": (".py",),
    "py.exe": (".py",),
    "python": (".py",),
    "python2": (".py",),
    "python3": (".py",),
    "python.exe": (".py",),
    "python3.exe": (".py",),
    "node": (".js", ".mjs", ".cjs"),
    "node.exe": (".js", ".mjs", ".cjs"),
}



def _effective_dequote_word(word: str) -> str:
    if len(word) >= 2 and word[0] in "\"'" and word[-1] == word[0]:
        return word[1:-1]
    return word


def _effective_syntax_supported(text: str) -> bool:
    quote: str | None = None
    index = 0

    while index < len(text):
        ch = text[index]
        step, next_quote, active = _quote_scan_step(text, index, quote)

        if active:
            if ch == "`":
                return False
            if ch == "$" and text.startswith("$(", index):
                return False
            if ch == "(":
                return False
            if ch == "{" and not (
                index > 0 and text[index - 1] == "$"
            ):
                return False
            if ch == "<" and text.startswith("<<", index):
                return False
            if ch == "&":
                if text.startswith("&&", index):
                    step = index + 2
                elif index > 0 and text[index - 1] == ">":
                    pass
                elif index + 1 < len(text) and text[index + 1] == ">":
                    pass
                else:
                    return False

        quote = next_quote
        index = step

    return quote is None


def _effective_structural_words(
    text: str,
) -> list[tuple[str, int, int]] | None:
    words: list[tuple[str, int, int]] = []
    quote: str | None = None
    start: int | None = None
    index = 0

    while index < len(text):
        ch = text[index]
        step, next_quote, active = _quote_scan_step(text, index, quote)

        if quote is None and active and (ch.isspace() or ch == ";"):
            if start is not None:
                words.append((text[start:index], start, index))
                start = None
        else:
            if start is None:
                start = index

        quote = next_quote
        index = step

    if quote is not None:
        return None
    if start is not None:
        words.append((text[start:], start, len(text)))
    return words


def _effective_word_tokens(text: str) -> list[str] | None:
    words: list[str] = []
    quote: str | None = None
    start: int | None = None
    index = 0

    while index < len(text):
        ch = text[index]
        step, next_quote, active = _quote_scan_step(text, index, quote)

        if quote is None and active and ch.isspace():
            if start is not None:
                words.append(text[start:index])
                start = None
        else:
            if start is None:
                start = index

        quote = next_quote
        index = step

    if quote is not None:
        return None
    if start is not None:
        words.append(text[start:])
    return words


def _effective_loop_part_without_terminator(
    fragment: str,
) -> str | None:
    boundary = fragment.rstrip(" \t\r\n")
    if boundary.endswith(";"):
        return boundary[:-1].rstrip()

    if fragment.rstrip(" \t").endswith("\n"):
        return boundary

    return None


def _effective_value_has_shell_operator(word: str) -> bool:
    quote: str | None = None
    index = 0

    while index < len(word):
        ch = word[index]
        step, next_quote, active = _quote_scan_step(word, index, quote)
        if active and ch in "&|<>;":
            return True
        quote = next_quote
        index = step

    return quote is not None


def _effective_for_loop_parts(
    text: str,
    words: list[tuple[str, int, int]],
) -> tuple[str, tuple[str, ...], str] | None:
    if not words or words[0][0] != "for":
        return None
    if text[: words[0][1]].strip():
        return None

    do_words = [word for word in words if word[0] == "do"]
    done_words = [word for word in words if word[0] == "done"]
    if len(do_words) != 1 or len(done_words) != 1:
        return None

    do_word = do_words[0]
    done_word = done_words[0]
    if words[-1][0] != "done":
        return None

    tail = text[done_word[2] :].strip()
    if tail not in ("", ";"):
        return None

    header_fragment = text[words[0][2] : do_word[1]]
    header = _effective_loop_part_without_terminator(header_fragment)
    if header is None:
        return None

    header_words = _effective_word_tokens(header)
    if header_words is None or len(header_words) < 3:
        return None
    if header_words[1] != "in":
        return None

    variable = header_words[0]
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", variable) is None:
        return None

    values: list[str] = []
    for raw_value in header_words[2:]:
        if any(marker in raw_value for marker in "$*?~[]"):
            return None
        if _effective_value_has_shell_operator(raw_value):
            return None
        values.append(_effective_dequote_word(raw_value))

    if not values:
        return None

    body_fragment = text[do_word[2] : done_word[1]]
    body = _effective_loop_part_without_terminator(body_fragment)
    if body is None or not body:
        return None

    body_words = _effective_structural_words(body)
    if body_words is None:
        return None
    if any(
        word[0] in ("for", "while", "until") for word in body_words
    ):
        return None

    return variable, tuple(values), body


def _effective_expand_loop_variable(
    body: str,
    variable: str,
    value: str,
) -> str:
    pattern = re.compile(
        rf"\$\{{{re.escape(variable)}\}}"
        rf"|\${re.escape(variable)}(?![A-Za-z0-9_])"
    )
    return pattern.sub(value, body)


def _effective_split_statements(
    text: str,
) -> list[str] | None:
    if not text.strip():
        return []

    statements: list[str] = []
    quote: str | None = None
    start = 0
    index = 0
    trailing_separator = False
    last_separator = ""

    while index < len(text):
        ch = text[index]
        step, next_quote, active = _quote_scan_step(text, index, quote)

        if active:
            separator: str | None = None
            if ch == ";":
                separator = ";"
            elif ch == "&" and text.startswith("&&", index):
                separator = "&&"
            elif ch == "|" and text.startswith("||", index):
                separator = "||"

            if separator is not None:
                segment = text[start:index].strip()
                if not segment:
                    return None
                statements.append(segment)
                start = index + len(separator)
                trailing_separator = True
                last_separator = separator
                step = start

        quote = next_quote
        index = step

    tail = text[start:].strip()
    if tail:
        statements.append(tail)
        trailing_separator = False
    elif not trailing_separator or last_separator != ";":
        return None

    return statements


def _effective_split_pipeline(
    text: str,
) -> list[str] | None:
    if not text.strip():
        return None

    segments: list[str] = []
    quote: str | None = None
    start = 0
    index = 0

    while index < len(text):
        ch = text[index]
        step, next_quote, active = _quote_scan_step(text, index, quote)

        if active and ch == "|":
            if text.startswith("||", index):
                return None
            segment = text[start:index].strip()
            if not segment:
                return None
            segments.append(segment)
            start = index + 1
            step = start

        quote = next_quote
        index = step

    if quote is not None:
        return None

    tail = text[start:].strip()
    if not tail:
        return None
    segments.append(tail)
    return segments


def _effective_active_redirect_index(word: str) -> int | None:
    quote: str | None = None
    index = 0

    while index < len(word):
        ch = word[index]
        step, next_quote, active = _quote_scan_step(word, index, quote)
        if active and (
            ch in "<>"
            or (
                ch == "&"
                and index + 1 < len(word)
                and word[index + 1] == ">"
            )
        ):
            return index
        quote = next_quote
        index = step

    return None


def _effective_redirect_parts(
    word: str,
) -> tuple[str | None, bool, bool]:
    redirect_index = _effective_active_redirect_index(word)
    if redirect_index is None:
        return word, False, False

    redirect_start = redirect_index
    prefix = word[:redirect_index]
    if prefix.isdigit():
        redirect_start = 0
        prefix = ""

    suffix = word[redirect_start:]

    duplicate_match = re.fullmatch(r"\d*>\&\d*", suffix)
    if duplicate_match is not None:
        target = suffix.split("&", 1)[1]
        return prefix or None, True, not bool(target)

    if suffix.startswith("&>"):
        return prefix or None, True, len(suffix) == 2

    ordinary_match = re.match(r"\d*(?:>>|>|<)", suffix)
    if ordinary_match is not None:
        attached_target = suffix[ordinary_match.end() :]
        return prefix or None, True, not bool(attached_target)

    return word, False, False


def _effective_strip_redirect_words(words: list[str]) -> list[str]:
    result: list[str] = []
    skip_next = False

    for word in words:
        if skip_next:
            skip_next = False
            continue

        prefix, is_redirect, consumes_next = _effective_redirect_parts(word)
        if not is_redirect:
            result.append(word)
        elif prefix:
            result.append(prefix)

        if is_redirect and consumes_next:
            skip_next = True

    return result


def _effective_command_basename(word: str) -> str:
    value = _effective_dequote_word(word)
    return value.replace("\\", "/").rsplit("/", 1)[-1]


def _effective_normalize_segment(segment: str) -> str | None:
    words = _effective_word_tokens(segment)
    if words is None:
        return None

    words = _effective_strip_redirect_words(words)
    if not words:
        return None

    values = [_effective_dequote_word(word) for word in words]
    first_basename = _effective_command_basename(values[0]).lower()

    script_suffixes = _EFFECTIVE_INTERPRETER_SCRIPT_SUFFIXES.get(first_basename)
    if script_suffixes is not None:
        script_index = next(
            (
                index
                for index, value in enumerate(values[1:], start=1)
                if value.lower().endswith(script_suffixes)
            ),
            None,
        )
        if script_index is not None:
            values = [
                value
                for index, value in enumerate(values)
                if index != 0
                and not (
                    0 < index < script_index and value.startswith("-")
                )
            ]

    if not values:
        return None

    normalized_values = [
        f'"{value}"'
        if not value or any(character.isspace() for character in value)
        else value
        for value in values
    ]
    return " ".join(normalized_values)


def _effective_reduce_statement(
    statement: str,
) -> tuple[str, ...] | None:
    pipeline = _effective_split_pipeline(statement)
    if pipeline is None:
        return None

    surviving_segments: list[str] = []
    for index, segment in enumerate(pipeline):
        words = _effective_word_tokens(segment)
        if words is None:
            return None

        head_words = _effective_strip_redirect_words(words)
        if not head_words:
            return None

        if index == 0:
            surviving_segments.append(segment)
        elif (
            _effective_command_basename(head_words[0])
            not in _EFFECTIVE_OUTPUT_CONSUMERS
        ):
            return None

    if len(surviving_segments) > 1:
        return None
    if not surviving_segments:
        return ()

    segment = surviving_segments[0]
    segment_words = _effective_word_tokens(segment)
    if segment_words is None:
        return None
    segment_words = _effective_strip_redirect_words(segment_words)
    if not segment_words:
        return None

    first_word = _effective_dequote_word(segment_words[0])
    if first_word == "cd" or _is_echo_statement(segment):
        return ()

    normalized = _effective_normalize_segment(segment)
    if normalized is None:
        return None
    return (normalized,)


def _effective_reduce_text(text: str) -> tuple[str, ...] | None:
    text = canonical_command_text(text)
    if not _effective_syntax_supported(text):
        return None

    words = _effective_structural_words(text)
    if words is None:
        return None

    if words and words[0][0] == "for":
        loop_parts = _effective_for_loop_parts(text, words)
        if loop_parts is None:
            return None

        variable, values, body = loop_parts
        result: list[str] = []
        for value in values:
            expanded_body = _effective_expand_loop_variable(
                body,
                variable,
                value,
            )
            reduced = _effective_reduce_text(expanded_body)
            if reduced is None:
                return None
            result.extend(reduced)

        output = tuple(result)
        if any("$" in invocation for invocation in output):
            return None
        return output

    if words and words[0][0] in ("while", "until"):
        return None

    if (
        any(word[0] in ("for", "while", "until") for word in words)
        and any(word[0] in ("do", "done") for word in words)
    ):
        return None

    statements = _effective_split_statements(text)
    if statements is None:
        return None

    result: list[str] = []
    for statement in statements:
        reduced = _effective_reduce_statement(statement)
        if reduced is None:
            return None
        result.extend(reduced)

    output = tuple(result)
    if any("$" in invocation for invocation in output):
        return None
    return output


def effective_invocation_texts(command: str) -> tuple[str, ...] | None:
    """Return each provably equivalent effective invocation in source order."""

    return _effective_reduce_text(canonical_command_text(command))


def _effective_action_digest(tool_name: str, text: str) -> str:
    payload = f"v5\x00{tool_name}\x00{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_effective_action_identities(
    tool_name: str,
    command: str | None,
) -> tuple[str, ...] | None:
    """Return v5 SHA-256 identities for each effective invocation."""

    if command is None:
        return None

    texts = effective_invocation_texts(command)
    if texts is None:
        return None

    return tuple(
        _effective_action_digest(tool_name, text)
        for text in texts
    )


def compute_effective_action_identity(
    tool_name: str,
    command: str | None,
) -> str | None:
    """Return a v5 identity only when exactly one invocation survives."""

    identities = compute_effective_action_identities(tool_name, command)
    if identities is None or len(identities) != 1:
        return None
    return identities[0]
