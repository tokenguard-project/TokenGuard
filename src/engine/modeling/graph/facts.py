"""Incremental facts kept alongside the observed direct-agent events.

``GraphFacts`` registers each arriving event once and answers the questions the
graph judgements ask at a cutoff: what a call requested, which results it has,
what state it ended in, which resource accesses happened, and which events
change what an agent can see.  Registration is append-only so its cost does not
grow with the history length.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from src.engine import settings
from src.engine.balance.shell_forms import numbered_output_range
from src.engine.modeling.graph.indexes import (
    AgentRun,
    AgentRunIndex,
    EventIndex,
    ResourceAccess,
    ResourceIndex,
    RunEvent,
)
from src.engine.modeling.observation.actions import (
    AdaptedCall,
    is_mcp_tool,
    is_read_only_mcp_tool,
)
from src.engine.modeling.observation.background import (
    arguments_dict,
    command_background,
    background_log_path,
)
from src.engine.modeling.observation.call_state import (
    CallState,
    _synthesize_call_state,
    completion_call_state,
)
from src.engine.modeling.observation.evidence import (
    CHECK_COMMAND,
    FILE_READ,
    FILES,
    NO_CHANGE,
    READ_ONLY_COMMAND,
    SEARCH,
    UNKNOWN,
    WEB,
    _COMMAND_WRITE_REDIRECT,
    _COMMAND_WRITE_SHAPE,
    _D1_APPLY_PATCH_TARGET,
    _D1_CODE_HEREDOC_HEADS,
    _D1_PS_CONTENT,
    _EVIDENCE_CD_PREFIX,
    _READ_TRUNCATION,
    _UNSAFE_PROGRAM_WRITE,
    _Visible,
    _a3_refused_event,
    _a3_user_word_event,
    _chain_head,
    _command_copy_move_paths,
    _command_segment_targets,
    _command_whole_file_target,
    _d1_provable_target,
    _d1_strip_heredoc_bodies,
    _latest_end_excluding,
    _recorded_undefined,
    _relative,
    _shown_range,
    _signature,
    _command_identity_text,
    _signature_parameters,
    end_of,
    may_be_same_file,
    normalize_path,
    visible_call,
)
from src.engine.modeling.observation.formats import _CLIENT_API_NOTICE, _mapping
from src.engine.modeling.observation.request_format import _get
from src.engine.semantics.message_origin import TEAMMATE_MESSAGE_PREFIX, is_human_message, message_effect_unknown
from src.engine.semantics.shell_effects import command_write_directories
from src.engine.semantics.command_views import (
    command_view,
    pipeline_base_text,
    split_compound_segments,
    view_payload_covered,
)
from src.engine.semantics.results import (
    TOOL_CALL_CANCELLED,
    TOOL_RESULT_FAILURE,
    TOOL_WRITE_READ_REQUIRED,
    TOOL_WRITE_VALIDATION_REJECTED,
    _A3_PERMISSION_DENIED,
    _ENVIRONMENT_FAILURE,
    _TRUNCATION,
    _UNCHANGED_STUB,
    tool_result_refusal,
    tool_result_user_text,
    tool_write_no_effect,
)
from src.engine.balance.shell_forms import without_stderr_redirects


# ── covered read-only observation (compound sub-observation / proven projection) ──

_COMMAND_PROOF_FAIL = re.compile(
    r"exit(?:ed)? (?:with )?code [1-9]|terminated.*timeout|exceeding timeout"
    r"|timed out|timeout exceeded",
    re.IGNORECASE,
)
_COMMAND_BODY_BUSY = re.compile(
    r"\b(?:pending|queued|in[ -]progress|still running|process running with"
    r"|running in background)\b|^\s*\*\s+.+\(ID \d+\)|:eyes\b",
    re.IGNORECASE | re.MULTILINE,
)
_COMMAND_LEASE = re.compile(r"\b(\S{1,200})[ \t]+(claimed|released)\b")
_COMMAND_ACTIVE_WORDS = re.compile(
    r"actively|active work|under.*work|still.*(?:running|working)"
    r"|continues.*completion|正在|仍在",
    re.IGNORECASE,
)
_COMMAND_PATH_TOKENS = re.compile(r"/[^\s\"';&|]+")
_COMMAND_EMPTY_RECEIPTS = frozenset(
    {"", "null", "(no output)", "(Bash completed with no output)"})
# Copilot IDE's run_in_terminal result is the IDE completion receipt, not the
# terminal output: the export keeps ``Status: **completed**`` and a null
# ``toolCallResult``.  Its ``content``/``textEditContent`` hold an editor
# snapshot, never what the command printed, so the command's result is unknown.
_COPILOT_TERMINAL_RECEIPT = re.compile(
    r'\A\s*\{\s*"vscodeToolId"\s*:\s*"run_in_terminal"')
_COPILOT_RECEIPT_NO_RESULT = re.compile(r'"toolCallResult"\s*:\s*null')
_COPILOT_RECEIPT_COMPLETED = re.compile(r"Status:\s*\*\*completed\*\*")
_COMMAND_PIPE_BOUND = re.compile(r"\|\s*(head|tail)\s+-n\s+(\d+)\s*$")
_COMMAND_PIPE_HEAD = re.compile(r"\|\s*head\s+(?:-n\s+|-)(\d+)\s*$")
_PROCESS_START_MARK = "Process running with session ID"
_PROCESS_END_MARK = "Process exited with code"
_HEREDOC_WRITE = re.compile(
    r"cat\s*>\s*([^\s]+)\s*<<\s*['\"]?(\w+)['\"]?\s*\n([\s\S]*?)\n\2")
_WORKER_ACTIVE = re.compile(
    r"\bworker\b.{0,35}\b(?:is active|is running|active now)"
    r"|\b(?:launching|assigning)\b.{0,60}\bworker\b",
    re.IGNORECASE,
)
_WORKER_NEGATED = re.compile(r"\bnot\b|\bno\b|didn.t", re.IGNORECASE)

# ── moving-window commands: the answer depends on when or where it runs ──────

_CLOCK_BOUND_ARG = re.compile(
    r"\b\d+\s*(?:second|minute|hour|day|week|month|year)s?\s+ago\b"
    r"|\bago\b|\byesterday\b|\bnow\b|\btoday\b|\btomorrow\b|\bmidnight\b",
    re.IGNORECASE,
)
_CLOCK_BOUND_PREDICATE = re.compile(
    r"(?<!\S)-(?:[acmB]min|[acmB]time|newer[acmB]t)\b")
_CLOCK_BOUND_EVAL = re.compile(r"\$\(\s*date\b|`[^`]*\bdate\b|\bdate\s+[+%]")


_SQL_SELECT = re.compile(r"^\s*select\b", re.IGNORECASE)
_SQL_FROM = re.compile(r"\bfrom\b", re.IGNORECASE)


def _constant_query_texts(adapted) -> list[str]:
    """SQL statements embedded in this call's arguments.

    A ``SELECT`` with no ``FROM`` clause names no mutable source; the
    statement alone determines the answer.
    """
    args = getattr(adapted, 'parameters', None) or {}
    texts = []
    stack = [args]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
        elif isinstance(cur, str) and _SQL_SELECT.match(cur):
            texts.append(cur)
    return texts


# ── observed-scope barrier: a writer invalidates only what it can touch ──────

_QUOTED_ARG = re.compile(r"'[^']*'|\"[^\"]*\"")
_SKIP_VALUE_FLAG = {"-m", "--message"}
_SCOPE_GIT_MUTATION = re.compile(
    r"(?:^|[\s;&|])git\s+(?:add|commit|rm|mv|tag|push|fetch|checkout|reset|"
    r"restore|stash|merge|rebase|pull|switch|clean|apply|cherry-pick|revert|"
    r"init|worktree|submodule\s+update)\b",
    re.IGNORECASE)
_SCOPE_MUTATION = re.compile(
    r"(?:^|[\s;&|])(?:touch|mkdir|rmdir|chmod|chown|chgrp|ln|install|truncate|"
    r"patch|apply_patch|dd)\b"
    r"|(?:^|[\s;&|])\S*python\S*\s+-m\s+(?:venv|virtualenv)\b"
    r"|(?:^|[\s;&|])\S*python\S*\s+-m\s+pip\s+"
    r"(?:install|uninstall|download|wheel)\b"
    r"|(?:^|[\s;&|])\S*mamba\s+run\b|(?:^|[\s;&|])\S*conda\s+run\b"
    r"|(?:^|[\s;&|])\S*(?:uv|poetry|pipenv)\s+run\b",
    re.IGNORECASE)
_PY_ENV_PKG = re.compile(
    r"(?P<interp>\S*python[\d.]*)\s+-m\s+pip\s+"
    r"(?:install|uninstall|download|wheel)\b", re.IGNORECASE)
_ENV_PKG_BARE = re.compile(
    r"(?:^|[\s;&|])pip[\d.]*\s+(?:install|uninstall)\b"
    r"|(?:^|[\s;&|])(?:conda|mamba|micromamba)\s+"
    r"(?:install|uninstall|remove|update|upgrade|create)\b"
    r"|(?:^|[\s;&|])uv\s+pip\s+(?:install|uninstall)\b"
    r"|(?:^|[\s;&|])(?:apt|apt-get|brew|dnf|yum)\s+"
    r"(?:install|uninstall|remove)\b",
    re.IGNORECASE)


def _env_pkg_root(command: str | None, cwd: str | None) -> str | None:
    """The env/system root a package-manager mutation provably writes.

    ``''`` marks an env mutation whose root cannot be resolved (a bare
    ``pip install`` on PATH); ``None`` marks a non-package command.  A
    ``python -m pip`` call resolves through its interpreter path.
    """
    rest = _strip_cd_prefix(command)
    match = _PY_ENV_PKG.search(rest)
    if match is not None:
        interp = match.group("interp")
        if "/" in interp or "\\" in interp:
            return _scope_root(normalize_path(interp, cwd))
        return ""
    if _ENV_PKG_BARE.search(rest):
        return ""
    return None
_SCOPE_DESTRUCTIVE = re.compile(
    r"(?:^|[\s;&|])(?:rm|rmdir|mv|move|move-item|cp|copy|copy-item|"
    r"truncate|dd|apply_patch|patch)\b"
    r"|(?:^|[\s;&|])git\s+(?:rm|mv|checkout|restore|clean|reset|merge|rebase|"
    r"pull|switch|apply|stash|cherry-pick|revert)\b",
    re.IGNORECASE)


def _strip_cd_prefix(command: str | None) -> str:
    """The command text after a leading ``cd DIR &&`` prefix, if any."""
    match = _EVIDENCE_CD_PREFIX.match(command or "")
    return command[match.end():] if match is not None else (command or "")


_ARG_SEGMENT = re.compile(r"&&|\|\||[;|]")
_ARG_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*=")
_PATCH_FAILED_WRITE = re.compile(
    r"Failed to find expected lines|Failed to find|patch rejected|Invalid patch"
    r"|Failed to read file",
    re.IGNORECASE,
)
_PACKAGE_INSTALL = re.compile(r"^cargo install\b")


def _command_path_args(command: str | None) -> tuple[str, ...]:
    """Path-looking argument words in a command, quoted text excluded.

    Both relative and absolute forms count; flag values that take free text
    (commit messages) are skipped so prose cannot masquerade as a source
    path.  A leading ``cd DIR &&`` prefix is ignored: the directory is the
    command's own cwd, not one of its operands.  Each segment's program
    word — and any ``VAR=value`` prefixes before it — is skipped too: the
    interpreter or tool being run is not one of the paths it rewrites.
    """
    rest = _strip_cd_prefix(command)
    if not rest:
        return ()
    found = []
    for segment in _ARG_SEGMENT.split(_QUOTED_ARG.sub(" ", rest)):
        words = segment.split()
        index = 0
        while index < len(words) and _ARG_ASSIGNMENT.match(words[index]):
            index += 1
        index += 1  # the program word
        skip = False
        for word in words[index:]:
            if skip:
                skip = False
                continue
            if word in _SKIP_VALUE_FLAG:
                skip = True
                continue
            token = word.strip("\"'").rstrip(";,&|")
            if not token or token.startswith("-") or "://" in token:
                continue
            if (token in {".", ".."} or "/" in token or "\\" in token
                    or re.fullmatch(r"[\w.~+\-]+\.[A-Za-z]{1,5}", token)):
                found.append(token)
    return tuple(dict.fromkeys(found))


def _command_text_paths(command: str | None) -> tuple[str, ...]:
    """Absolute path-looking substrings anywhere in a command's text.

    ``_command_path_args`` reads shell operands only and drops quoted text, so
    a path passed inside a heredoc/script body (``python3 - <<'PY' ...
    Path('/repo/src/x.py')``) is invisible to it.  The definition's
    invalidation is by a command whose text names the source, so such a path
    still counts; only absolute forms are taken to keep a bare basename from
    matching a different directory's file.
    """
    if not isinstance(command, str) or not command:
        return ()
    found: list[str] = []
    for match in re.finditer(
            r"(?<![\w./\\-])(?:/[^\s'\"`;|&()<>]+|[A-Za-z]:[\\/][^\s'\"`;|&()<>]+)",
            command):
        token = match.group(0).rstrip(".,:;)]")
        if not token or "://" in token:
            continue
        found.append(token)
    return tuple(dict.fromkeys(found))


_REF_ONLY_GIT = re.compile(r"^(?:git|sudo\s+git)\s+(?:add|commit|push|fetch|tag)\b",
                           re.IGNORECASE)


def _command_ref_only(command: str | None) -> bool:
    """Every segment an index/ref-only git verb (add/commit/push/fetch/tag).

    11-18: ``commit`` joins the list.  It records the index as a new commit and
    never rewrites working-tree content, so ``git add a.py && git commit -m x``
    names a.py without changing it, exactly like ``git add a.py`` alone.

    Such a command names paths but never rewrites working-tree content, so
    its operands cannot be write targets for a content observation.  They
    still count as bare repo mutations for cwd-scoped status reads.
    """
    # 11-18: quoted text (a commit message such as "fix a; relabel b") is not a
    # command separator, so drop it before splitting segments.
    rest = _QUOTED_ARG.sub(" ", _strip_cd_prefix(command))
    segments = [s.strip() for s in _ARG_SEGMENT.split(rest) if s.strip()]
    return bool(segments) and all(_REF_ONLY_GIT.match(s) for s in segments)


_DOC_WRITER_HEADS = frozenset({"cat", "echo", "printf"})


def _doc_only_shell_write_targets(command: str | None, cwd: str | None) -> frozenset[str]:
    """11-18: files a plain ``cat``/``echo``/``printf`` redirection writes, when all are Markdown/reST.

    Such a command runs nothing else, so for a pytest rerun it is the same
    documentation write as an edit-tool write of those files, which
    ``valid_observations`` already ignores.  Anything else in the command
    (a script, a package manager, a git verb) returns nothing.
    """
    if not command:
        return frozenset()
    body = _QUOTED_ARG.sub(" ", _strip_cd_prefix(_d1_strip_heredoc_bodies(command)))
    for segment in _ARG_SEGMENT.split(body):
        words = segment.split()
        while words and _ARG_ASSIGNMENT.match(words[0]):
            words = words[1:]
        if words and words[0] not in _DOC_WRITER_HEADS:
            return frozenset()
    targets = _command_write_targets(command, cwd)
    if targets and all(target.casefold().endswith((".md", ".rst")) for target in targets):
        return targets
    return frozenset()


# 11-18: a formatter's own report of a file it rewrote, and how a command left
# running in a shell session is named and polled (Codex exec_command/write_stdin).
_REPORTED_FORMAT = re.compile(
    r"^[ \t]*(?:re)?formatted[ \t]+(?P<path>[\w.\-/\\]+\.\w+)[ \t]*$", re.MULTILINE)
_SESSION_STARTED = re.compile(r"Process running with session ID (\d+)")
_SESSION_POLL_TOOLS = frozenset({"write_stdin"})


# 11-18: ``mkdir`` only adds empty directories.  Git tracks files, so status,
# diff and log never show one; a file read, a content reader or a check run
# does not see one either.  Only a listing (ls, find, tree, a list tool) does.
_MKDIR_HEADS = frozenset({"mkdir", "md"})
_DIR_BLIND_HEADS = frozenset({
    "git", "cat", "head", "tail", "wc", "grep", "rg", "sed", "awk", "jq", "diff",
    "nl", "sort", "uniq"})


def _segment_heads(command: str | None) -> list[str]:
    """11-18: each segment's program word (after ``VAR=`` prefixes), quoted text dropped."""
    heads = []
    for segment in _ARG_SEGMENT.split(_QUOTED_ARG.sub(" ", _strip_cd_prefix(command))):
        words = segment.split()
        while words and _ARG_ASSIGNMENT.match(words[0]):
            words = words[1:]
        if words:
            heads.append(words[0].replace("\\", "/").rsplit("/", 1)[-1].casefold())
    return heads


def _mutates_beyond_mkdir(command: str | None) -> bool:
    """11-18: whether the command still mutates once its ``mkdir`` segments are dropped."""
    kept = []
    for segment in _ARG_SEGMENT.split(_QUOTED_ARG.sub(" ", _strip_cd_prefix(command))):
        words = segment.split()
        while words and _ARG_ASSIGNMENT.match(words[0]):
            words = words[1:]
        if words and words[0].replace("\\", "/").rsplit("/", 1)[-1].casefold() in _MKDIR_HEADS:
            continue
        if segment.strip():
            kept.append(segment)
    return bool(kept) and _command_mutates(" && ".join(kept))


def _empty_dir_blind(observation: str | None, command: str | None) -> bool:
    """11-18: whether an observation cannot see a newly created empty directory."""
    if observation in {FILE_READ, CHECK_COMMAND}:
        return True
    if observation == READ_ONLY_COMMAND:
        heads = _segment_heads(command)
        return bool(heads) and all(head in _DIR_BLIND_HEADS for head in heads)
    return False


def _command_mutates(command: str | None) -> bool:
    """Whether a command's shape is provably a filesystem/repo mutation.

    Verb scanning runs on the dequoted text so a pattern like
    ``rg 'pip install'`` cannot masquerade as a package write.
    """
    if not command:
        return False
    rest = _QUOTED_ARG.sub(" ", _strip_cd_prefix(command))
    return bool(
        _SCOPE_GIT_MUTATION.search(rest)
        or _SCOPE_MUTATION.search(rest)
        or _UNSAFE_PROGRAM_WRITE.search(rest.strip())
        or _COMMAND_WRITE_SHAPE.search(rest)
        or _COMMAND_WRITE_REDIRECT.search(without_stderr_redirects(command)))


def _command_write_targets(command: str | None, cwd: str | None) -> frozenset[str]:
    """Every file a command provably replaces wholesale, all segments."""
    if not command:
        return frozenset()
    targets: list[str] = []
    for segment in re.split(r"&&|\|\||;", _d1_strip_heredoc_bodies(command)):
        targets.extend(_command_segment_targets(segment))
    return frozenset(normalize_path(target, cwd) for target in targets)


# ── heredoc interpreter-body write literals (RQ1_A1_SCRIPT_WRITES) ──────────
#
# A ``python3 - <<'PY'``-style command keeps its path operands inside the
# script body, invisible to the command-line parsers above.  Only literal
# paths in a write position count: ``open(p, mode)`` with a mutating mode,
# ``Path(p).write_*`` and the other mutating ``Path`` verbs (on the literal
# or on a variable bound to ``Path(p)``), ``os``/``shutil``/node-``fs``
# mutation calls, ``apply_patch`` section paths, and shell write segments
# inside a shell-script body.  Read-only mentions never count: ``open(p)``
# or ``Path(p).read_text()`` produce no target.  Relative literals resolve
# against the cwd in effect at the heredoc (the last ``cd`` before it),
# else the call's own cwd.

_HEREDOC_MARK = re.compile(r"<<-?\s*['\"]?(\w+)")
_HEREDOC_CD = re.compile(
    r"\bcd\s+(?:'(?P<sq>[^'\n]*)'|\"(?P<dq>[^\"\n]*)\"|(?P<bare>[^\s;&|'\"]+))")
_HEREDOC_CD_SEGMENT = re.compile(
    r"\s*cd\s+(?:'(?P<sq>[^']*)'|\"(?P<dq>[^\"]*)\"|(?P<bare>[^\s;&|'\"]+))\s*")
_SCRIPT_SHELL_HEADS = frozenset({"bash", "sh", "zsh", "ksh", "pwsh", "powershell"})
_SCRIPT_CHDIR = re.compile(r"\bos\.chdir\s*\(\s*['\"](?P<path>[^'\"]+)['\"]")
_SCRIPT_OPEN = re.compile(
    r"\bopen\s*\(\s*(?P<arg>['\"](?P<path>[^'\"]+)['\"]|(?P<argvar>[A-Za-z_]\w*))"
    r"\s*,\s*['\"](?P<mode>[^'\"]*)['\"]")
_SCRIPT_WRITE_OPEN = frozenset("wax+")
_SCRIPT_PATH_BIND = re.compile(
    r"\b(?P<var>[A-Za-z_]\w*)(?:\s*:\s*[^=\n]+)?=\s*"
    r"(?:pathlib\.)?Path\s*\(\s*(?P<arg>['\"](?P<path>[^'\"]+)['\"]|"
    r"(?P<argvar>[A-Za-z_]\w*))\s*\)")
_SCRIPT_PATH_CALL = re.compile(
    r"(?:pathlib\.)?Path\s*\(\s*(?P<arg>['\"](?P<path>[^'\"]+)['\"]|"
    r"(?P<argvar>[A-Za-z_]\w*))\s*\)"
    r"(?:\s*\.\s*\w+\s*\(\s*\))*\s*\.\s*(?P<call>\w+)\s*\((?P<args>[^()\n]*)")
_SCRIPT_FOR = re.compile(
    r"\bfor\s+(?P<vars>[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s+in\s+"
    r"(?P<src>\[[^\]\n]*\]|\{[^\}\n]*\}|[A-Za-z_]\w*(?:\.\w+\(\s*\))?)\s*(?:[:,]|$)")
_SCRIPT_COLL_BIND = re.compile(
    r"^\s*(?P<var>[A-Za-z_]\w*)\s*=\s*(?P<rest>[{\[])")
_SCRIPT_BOUND_CALL = re.compile(
    r"\b(?P<var>[A-Za-z_]\w*)\s*\.\s*(?P<call>\w+)\s*\((?P<args>[^()\n]*)")
_SCRIPT_WRITE_METHODS = frozenset({
    "write_text", "write_bytes", "unlink", "rmdir", "mkdir", "touch", "chmod",
    "rename", "replace", "symlink_to", "hardlink_to", "link_to"})
_SCRIPT_LINK_METHODS = frozenset(
    {"rename", "replace", "symlink_to", "hardlink_to", "link_to"})
_SCRIPT_LIB_CALL = re.compile(
    r"\b(?P<func>os\.(?:remove|unlink|rmdir|mkdir|makedirs|chmod|chown|"
    r"truncate|removedirs|rename|replace|symlink|link)|shutil\.(?:move|rmtree|"
    r"chown|copyfile|copy|copy2|copytree)|(?:fs|fsp)\.\w*(?:write|append|rm|"
    r"unlink|mkdir|truncate|rename|copy|move)\w*)\s*\((?P<args>[^()\n]*)")
_SCRIPT_LIB_ALL = {"rename", "replace", "move", "renames", "renameSync", "moveSync"}
_SCRIPT_LIB_LAST = {"symlink", "link", "copyfile", "copy", "copy2", "copytree",
                    "copyFileSync", "copyFile", "cpSync", "cp"}
_SCRIPT_LITERAL = re.compile(r"['\"](?P<path>[^'\"\n]+)['\"]")
_SCRIPT_PATCH_TARGET = re.compile(
    r"\*\*\*\s+(?:(?:Add|Update|Delete) File|Move to):\s*(?P<path>[^\n]+)")


def _script_context_cwd(context_lines: list[str], cwd: str | None) -> str | None:
    """The cwd in effect after the shell-level ``cd`` verbs seen so far."""
    base = cwd
    for match in _HEREDOC_CD.finditer("\n".join(context_lines)):
        directory = match.group("sq") or match.group("dq") or match.group("bare")
        if directory:
            base = normalize_path(directory, base)
    return base


def _script_call_targets(path: str, call: str, args: str) -> list[str]:
    """The paths a ``receiver.call(args)`` writes, if the verb mutates."""
    if call in _SCRIPT_WRITE_METHODS:
        targets = [path]
        if call in _SCRIPT_LINK_METHODS:
            targets.extend(match.group("path")
                           for match in _SCRIPT_LITERAL.finditer(args or ""))
        return targets
    if call == "open":
        mode = _SCRIPT_LITERAL.search(args or "")
        if mode is not None and set(mode.group("path")) & _SCRIPT_WRITE_OPEN:
            return [path]
    return []


def _script_lib_targets(func: str, args: str) -> tuple[str, ...]:
    """The literal arguments a mutating library call provably writes."""
    literals = [match.group("path")
                for match in _SCRIPT_LITERAL.finditer(args or "")]
    if not literals:
        return ()
    tail = func.rsplit(".", 1)[-1]
    if tail in _SCRIPT_LIB_ALL:
        return tuple(literals)
    if tail in _SCRIPT_LIB_LAST:
        return tuple(literals[-1:])
    return tuple(literals[:1])


def _collection_literals(text: str) -> list[str]:
    """Top-level string members of a dict/list literal.

    A dict contributes its keys — what ``for key in mapping:`` iterates —
    while nested members stay invisible because only top-level elements
    become the loop variable's values.  A list or tuple contributes every
    string element.
    """
    text = text.strip()
    if not text or text[0] not in "{[":
        return []
    is_map = text[0] == "{"
    depth, index, found = 0, 0, []
    while index < len(text):
        char = text[index]
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                break
        elif char in "'\"":
            end = index + 1
            while end < len(text) and text[end] != char:
                if text[end] == "\\":
                    end += 1
                end += 1
            if end >= len(text):
                break
            if depth == 1 and (not is_map
                               or text[end + 1:].lstrip()[:1] == ":"):
                found.append(text[index + 1:end])
            index = end
        index += 1
    return found


def _script_for_literals(src: str, collections: dict[str, list[str]]) -> list[str]:
    """The literals a ``for`` loop's iteration source yields."""
    src = src.strip()
    match = re.fullmatch(
        r"(?P<name>[A-Za-z_]\w*)(?:\.(?P<how>keys|items|values)\(\s*\))?", src)
    if match is None:
        return _collection_literals(src)
    if match.group("how") == "values":
        return []
    return list(collections.get(match.group("name"), ()))


def _script_arg_paths(match: "re.Match[str]", bound: dict[str, list[str]],
                      loop_vars: dict[str, list[str]]) -> list[str]:
    """The literal paths a call's first argument resolves to."""
    literal = match.groupdict().get("path")
    if literal is not None:
        return [literal]
    name = match.groupdict().get("argvar")
    if name in bound:
        return list(bound[name])
    if name in loop_vars:
        return list(loop_vars[name])
    return []


def _shell_body_targets(body_lines: list[str], base: str | None) -> list[str]:
    """Write targets of a shell-script heredoc body, line by line."""
    found: list[str] = []
    local = base
    for line in body_lines:
        for segment in re.split(r"&&|\|\||;", line):
            cd_match = _HEREDOC_CD_SEGMENT.fullmatch(segment)
            if cd_match is not None:
                directory = (cd_match.group("sq") or cd_match.group("dq")
                             or cd_match.group("bare"))
                if directory:
                    local = normalize_path(directory, local)
                continue
            found.extend(normalize_path(target, local)
                         for target in _command_segment_targets(segment))
            if _command_mutates(segment):
                found.extend(normalize_path(token, local)
                             for token in _command_path_args(segment))
    return found


def _code_body_targets(body_lines: list[str], base: str | None) -> list[str]:
    """Literal write paths of an interpreter-script heredoc body."""
    found: list[str] = []
    bound: dict[str, list[str]] = {}
    collections: dict[str, list[str]] = {}
    loop_vars: dict[str, list[str]] = {}
    coll_var: str | None = None
    coll_depth = 0
    coll_parts: list[str] = []
    local = base
    for line in body_lines:
        if coll_var is not None:
            coll_parts.append(line)
            coll_depth += (line.count("{") + line.count("[")
                           - line.count("}") - line.count("]"))
            if coll_depth <= 0:
                collections[coll_var] = _collection_literals("".join(coll_parts))
                coll_var = None
            continue
        match = _SCRIPT_COLL_BIND.match(line)
        if match is not None:
            opening = line.index(match.group("rest"))
            coll_var, coll_parts = match.group("var"), [line[opening:]]
            coll_depth = sum(line.count(c) for c in "{[") - sum(
                line.count(c) for c in "}]")
            if coll_depth <= 0:
                collections[coll_var] = _collection_literals(coll_parts[0])
                coll_var = None
            continue
        match = _SCRIPT_CHDIR.search(line)
        if match is not None:
            local = normalize_path(match.group("path"), local)
        match = _SCRIPT_FOR.search(line)
        if match is not None:
            names = [name.strip() for name in match.group("vars").split(",")]
            literals = _script_for_literals(match.group("src"), collections)
            if names and literals:
                loop_vars[names[0]] = literals
        for match in _SCRIPT_OPEN.finditer(line):
            if set(match.group("mode")) & _SCRIPT_WRITE_OPEN:
                found.extend(normalize_path(path, local)
                             for path in _script_arg_paths(
                                 match, bound, loop_vars))
        for match in _SCRIPT_PATH_BIND.finditer(line):
            bound[match.group("var")] = _script_arg_paths(
                match, bound, loop_vars)
        for match in _SCRIPT_PATH_CALL.finditer(line):
            for path in _script_arg_paths(match, bound, loop_vars):
                found.extend(
                    normalize_path(item, local)
                    for item in _script_call_targets(
                        path, match.group("call"), match.group("args")))
        for match in _SCRIPT_BOUND_CALL.finditer(line):
            for path in bound.get(match.group("var"), ()):
                found.extend(
                    normalize_path(item, local)
                    for item in _script_call_targets(
                        path, match.group("call"), match.group("args")))
        for match in _SCRIPT_LIB_CALL.finditer(line):
            found.extend(normalize_path(path, local)
                         for path in _script_lib_targets(
                             match.group("func"), match.group("args")))
        for match in _D1_PS_CONTENT.finditer(line):
            found.append(normalize_path(match.group("path"), local))
        for match in _SCRIPT_PATCH_TARGET.finditer(line):
            found.append(normalize_path(
                match.group("path").strip().strip("'\""), local))
    return [path for path in found if _d1_provable_target(path)]


def _script_body_targets(head: str, body_lines: list[str],
                         base: str | None) -> list[str]:
    """Write literals of one heredoc body, by the kind of sink it feeds."""
    if head not in _D1_CODE_HEREDOC_HEADS:
        return ()
    if head in _SCRIPT_SHELL_HEADS:
        return (_shell_body_targets(body_lines, base)
                + _code_body_targets(body_lines, base))
    return _code_body_targets(body_lines, base)


def _script_body_write_paths(command: str | None, cwd: str | None) -> frozenset[str]:
    """Every literal path a heredoc interpreter body in the command writes."""
    if not command:
        return frozenset()
    found: list[str] = []
    context: list[str] = []
    body: list[str] | None = None
    ending = ""
    head = ""
    base: str | None = None
    for line in command.split("\n"):
        if body is not None:
            if line.strip() == ending:
                found.extend(_script_body_targets(head, body, base))
                body = None
            else:
                body.append(line)
            continue
        match = _HEREDOC_MARK.search(line)
        if match is None:
            context.append(line)
            continue
        ending = match.group(1)
        prefix = re.split(r"&&|\|\||[|;&]", line[: match.start()])[-1]
        head = _chain_head(prefix.strip().split(" ", 1)[0]) if prefix.strip() else ""
        base = _script_context_cwd(context + [line[: match.start()]], cwd)
        context.append(line[: match.start()])
        body = []
    if body is not None:
        found.extend(_script_body_targets(head, body, base))
    return frozenset(found)


# ── search-root proven targets (RQ1_A1_SEARCH_ROOTS) ────────────────────────

_SEARCH_DIR_PARAMS = ("path", "root", "dir", "directory", "folder",
                      "root_dir", "search_path", "base_dir")
_SEARCH_LIST_PARAMS = ("paths", "roots", "dirs")
_SEARCH_GLOB_PARAMS = ("glob", "file_pattern", "include_pattern",
                       "filePattern", "file_glob", "include")


def _file_glob_root(pattern: str, cwd: str | None) -> str | None:
    """The directory a file-glob pattern provably enumerates.

    The literal directory prefix before the first glob metacharacter,
    resolved under cwd.  A bare ``*.ts``/``**/*.py`` or a filename-prefix
    glob enumerates cwd itself.  A content regex — parens, alternation,
    anchors or a ``\\x`` character class escape — names no location.
    """
    text = pattern.strip()
    if not text or re.search(r"[()|^$]|\\[A-Za-z]", text):
        return None
    prefix = re.split(r"[*?\[\]{}]", text, maxsplit=1)[0]
    if not prefix or ("/" not in prefix and "\\" not in prefix):
        return normalize_path(".", cwd) if cwd else None
    return normalize_path(prefix.rstrip("/\\"), cwd)


def _search_root_targets(adapted: "AdaptedCall") -> frozenset[str]:
    """The roots a search call provably enumerates.

    Explicit directory parameters first, then the literal directory
    prefix of a file-glob parameter; a search that names nothing at all
    enumerates its cwd.  A content-regex ``pattern`` parameter is not a
    location and contributes no root.
    """
    params = _mapping(getattr(adapted, "parameters", None) or {})
    roots: set[str] = set()
    for key in _SEARCH_DIR_PARAMS:
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            roots.add(normalize_path(value, adapted.cwd))
    for key in _SEARCH_LIST_PARAMS:
        value = params.get(key)
        if isinstance(value, (list, tuple)):
            roots.update(normalize_path(item, adapted.cwd)
                         for item in value
                         if isinstance(item, str) and item.strip())
    for key in (*_SEARCH_GLOB_PARAMS, "pattern"):
        value = params.get(key)
        if isinstance(value, str):
            root = _file_glob_root(value, adapted.cwd)
            if root is not None:
                roots.add(root)
    if not roots and adapted.cwd:
        roots.add(normalize_path(adapted.cwd, None))
    return frozenset(roots)


def _scope_root(path: str) -> str:
    """The package/env root an absolute path belongs to."""
    parts = path.split("/")
    if len(parts) >= 3 and parts[-2] in {"bin", "sbin", "Scripts", "scripts"}:
        return "/".join(parts[:-2])
    return "/".join(parts[:-1]) or "/"


def _command_scope(command: str | None, adapted: "AdaptedCall") -> frozenset[str] | None:
    """The filesystem roots a read-only command provably observes.

    A command that names absolute paths outside its cwd reads those roots
    and not the working tree; one naming nothing outside reads the working
    tree itself.  A leading ``cd DIR &&`` prefix is ignored, like
    ``_command_read_path_tokens``.  When no cwd resolves, a provably
    non-local read (remote/device/process state) observes nothing these
    writers can touch — an empty scope — while any local read gets
    ``None``: its scope is unresolvable, so the caller must fall back to
    the unscoped barriers rather than prove every writer innocent.
    """
    cwd = normalize_path(adapted.cwd, None) if adapted.cwd else None
    tokens = {normalize_path(token, None)
              for token in _COMMAND_PATH_TOKEN.findall(_strip_cd_prefix(command))}
    outside = {token for token in tokens
               if cwd is None or not (token == cwd or token.startswith(cwd + "/"))}
    if outside:
        return frozenset(_scope_root(token) for token in outside)
    if cwd:
        return frozenset({cwd})
    from src.engine.semantics.shell_words import command_effect
    if command_effect(command) == "remote":
        return frozenset()
    return None


def _clock_bound(command: str | None) -> bool:
    """A wall-clock-bound command: its answer names a window that moves with
    the current time, so a repeat asks a fresh question rather than the same
    already-known one.  Covers relative-time argument bounds and run-time
    clock evaluation."""
    if command is None:
        return False
    return bool(_CLOCK_BOUND_ARG.search(command) or _CLOCK_BOUND_PREDICATE.search(command)
                or _CLOCK_BOUND_EVAL.search(command))


def _remote_bound(command: str | None) -> bool:
    """A remote/process-state command: the answer lives outside the recorded
    session and can change without any event between two calls.  Identical
    repeats poll moving state, but earlier output still covers a smaller
    later projection, so only the identical-repeat path is excluded."""
    if command is None:
        return False
    from src.engine.semantics.shell_words import command_effect
    return command_effect(command) == "remote"


def result_outcome(event: Any) -> str | None:
    """The §5 outcome of one tool result, or ``None`` when its status is unstated."""
    text = event.content or ""
    refusal = tool_result_refusal(text)
    if refusal is not None:
        return refusal
    if TOOL_CALL_CANCELLED.search(text):
        return "interrupted"
    if _A3_PERMISSION_DENIED.search(text):
        return "rejected"
    if event.status == "error":
        return "env_failed" if _ENVIRONMENT_FAILURE.search(text) else "failed"
    if event.status == "success":
        return "ok"
    if TOOL_RESULT_FAILURE.search(text):
        return "failed"
    return None


def _raw_tool_name(adapted: AdaptedCall) -> str:
    return str(_get(adapted.call, "tool_name_raw") or "")


def _command_text(adapted: AdaptedCall) -> str | None:
    command = adapted.tool_action.command
    return command if isinstance(command, str) and command.strip() else None


def _copilot_terminal_receipt(content: str | None) -> bool:
    """A Copilot IDE ``run_in_terminal`` receipt with no result body."""
    if not isinstance(content, str) or not content:
        return False
    return bool(
        _COPILOT_TERMINAL_RECEIPT.match(content)
        and _COPILOT_RECEIPT_NO_RESULT.search(content)
        and _COPILOT_RECEIPT_COMPLETED.search(content)
    )


def _copilot_terminal_receipt_call(adapted: AdaptedCall) -> bool:
    """Only Copilot IDE's terminal calls: SpecStory export, run_in_terminal."""
    return (adapted.family == "specstory"
            and adapted.operation == "shell_command"
            and _raw_tool_name(adapted) == "run_in_terminal")


_COMMAND_PATH_TOKEN = re.compile(
    r"[A-Za-z]:[\\/][\w.~+\-]*(?:[\\/][\w.~+\-]+)*"
    r"|(?<![\w.~+\\/-])(?:/[\w.~+\-]+){2,}")
_LEADING_CD_AND = re.compile(r"^\s*cd\s+\S+\s*&&")


def _command_read_path_tokens(command: str | None) -> tuple[str, ...]:
    """Absolute paths a command names, beyond its own ``cd DIR &&`` prefix.

    Weak tokens (relative names, short paths) are dropped: only a token with a
    dotted last segment or ten-plus characters can be a telling overlap.
    """
    if not command:
        return ()
    text = _LEADING_CD_AND.sub("", command)
    return tuple({token for token in _COMMAND_PATH_TOKEN.findall(text)
                  if len(token) >= 10
                  or "." in re.split(r"[/\\]", token)[-1]})


def named_write_paths(adapted: AdaptedCall) -> tuple[str, ...]:
    """The paths a command names as written, in destination-first order."""
    command = _command_text(adapted)
    if command is None:
        return ()
    whole = _command_whole_file_target(command)
    if whole:
        return (normalize_path(whole, adapted.cwd),)
    parsed = _command_copy_move_paths(command, adapted.cwd)
    if parsed is None:
        return ()
    source, destination = parsed
    match = _EVIDENCE_CD_PREFIX.match(command)
    rest = command[match.end():] if match is not None else command
    program = rest.strip().split(None, 1)[0].casefold() if rest.strip() else ""
    return (source, destination) if program == "mv" else (destination,)


def write_effect(adapted: AdaptedCall, evidence: Any) -> tuple[str, str]:
    """Map one call to the spec's seven write effects, with its evidence."""
    if evidence.change == FILES:
        return "structured_write", f"operation:{adapted.operation}"
    if adapted.operation == "process_io" and evidence.change != NO_CHANGE:
        return "process_control", f"tool:{_raw_tool_name(adapted)}"
    if evidence.observation in {FILE_READ, SEARCH, READ_ONLY_COMMAND, WEB}:
        return "read_only", f"observation:{evidence.observation}"
    if evidence.change == NO_CHANGE:
        return "read_only", "no_change"
    command = _command_text(adapted)
    if command is not None and named_write_paths(adapted):
        return "named_write", "command_names_path"
    if command is not None and (
        _UNSAFE_PROGRAM_WRITE.search(command.strip())
        or _COMMAND_WRITE_SHAPE.search(command)
        or _COMMAND_WRITE_REDIRECT.search(without_stderr_redirects(command))
    ):
        return "broad_write", "command_shape"
    if evidence.observation == CHECK_COMMAND:
        return "broad_write", "command_shape"
    raw_name = _raw_tool_name(adapted)
    if is_mcp_tool(raw_name) and not is_read_only_mcp_tool(raw_name):
        return "external_action", "mcp_non_read"
    return "unrecognized", "no_rule"


def _original_id(adapted: AdaptedCall) -> str | None:
    value = _get(adapted.call, "original_call_id")
    return str(value) if value is not None else None


class GraphFacts:
    """Incremental indexes fed by every event the builder observes."""

    def __init__(self, events: list, adapted: Mapping[str, AdaptedCall]) -> None:
        self.events = events
        self.adapted = adapted
        self.resources = ResourceIndex()
        self.runs = AgentRunIndex()
        self.run_events = EventIndex()
        self._request_at: dict[str, int] = {}
        self._results: dict[str, list[tuple[int, Any]]] = {}
        self._completions: dict[str, tuple[int, str]] = {}
        self._endings: dict[str, tuple[int, str | None]] = {}
        self._tool_names: dict[str, str] = {}
        self._call_events: dict[str, Any] = {}
        self._forced_background: set[str] = set()
        self._call_runs: dict[str, str] = {}
        self._original_calls: dict[str, list[str]] = {}
        self._spawn_runs: dict[str, list[AgentRun]] = {}
        self._visible: dict[str, _Visible] = {}
        # Lazily built path → naming calls index for ``valid_observations``.
        # It is extended as each new call registers, so the answer never
        # depends on when the graph happened to be built.
        self._named_source_index: dict[str, list[_Visible]] | None = None
        self._file_writers: list[_Visible] = []
        self._unknown_writers: list[_Visible] = []
        self._named_writers: list[_Visible] = []
        self._directory_writers: list[_Visible] = []
        self._log_producers: dict[str, list[tuple[int, str, str]]] = {}
        self._listing_signatures: dict[str, str] = {}
        self._validation_rejected: dict[str, int] = {}
        self._read_required: dict[str, int] = {}
        self._refused: dict[str, int] = {}
        self._contents: dict[str, list[tuple[int, str, bool]]] = {}
        self._script_sources: dict[str, list[tuple[int, str]]] | None = None

    # ── incremental registration ─────────────────────────────────────────────

    def observe(self, event: Any, position: int) -> None:
        for completion in event.source_ref.get("call_completions", ()):
            self._completions.setdefault(completion["call_id"], (position, completion["status"]))
        run_id = event.agent_run or "main"
        known = self.runs.get(run_id) is not None
        run = self.runs.touch(run_id, event.event_id)
        if not known:
            if run.spawn_call is not None:
                run.parent_run = self._call_runs.get(run.spawn_call)
                self._spawn_runs.setdefault(run.spawn_call, []).append(run)

        if event.kind == "tool_call":
            self._observe_call(event, position, run_id)
        elif event.kind == "tool_result":
            self._observe_result(event, position)
        elif event.kind == "background_end":
            self._observe_background_end(event, position)
        elif event.kind == "context_reset":
            self._add_event(position, "full_compaction", run_id, (), event.event_id)
        elif event.kind == "context_trim":
            call_ids = tuple(dict.fromkeys(
                call_id
                for original in event.source_ref.get("compacted_tool_ids", ())
                for call_id in self._original_calls.get(str(original), ())
            ))
            self._add_event(position, "partial_compaction", run_id, call_ids, event.event_id)
        elif event.kind == "message":
            self._observe_message(event, position, run_id)

    def _observe_call(self, event: Any, position: int, run_id: str) -> None:
        call_id = event.call_id
        if not call_id:
            return
        self._request_at[call_id] = position
        self._call_runs[call_id] = run_id
        self._call_events[call_id] = event
        arguments = event.arguments if event.arguments is not None else event.arguments_raw
        if command_background(arguments):
            self._forced_background.add(call_id)
        adapted = self.adapted.get(call_id)
        if adapted is None:
            return
        self._tool_names[call_id] = _raw_tool_name(adapted)
        original = _original_id(adapted)
        if original is not None:
            self._original_calls.setdefault(original, []).append(call_id)
        self._register_resources(adapted, event, position, run_id)

    def _observe_result(self, event: Any, position: int) -> None:
        call_id = event.call_id
        text = event.content or ""
        user_words = tool_result_user_text(text, self._tool_names.get(call_id) if call_id else None)
        if _a3_user_word_event(event) and not user_words:
            self._add_event(position, "a3_user_words_in_result", event.agent_run or "main",
                            (call_id,) if call_id else (), event.event_id)
        if user_words and not call_id:
            self._add_event(position, "unbound_user_words_in_result", event.agent_run or "main",
                            (), event.event_id)
        if not call_id:
            return
        self._results.setdefault(call_id, []).append((position, event))
        log = background_log_path(text)
        if log is not None:
            path = normalize_path(log, None)
            self._log_producers.setdefault(path, []).append((position, call_id, event.event_id))
        if TOOL_WRITE_VALIDATION_REJECTED.search(text):
            self._validation_rejected.setdefault(call_id, position)
        if TOOL_WRITE_READ_REQUIRED.search(text):
            self._read_required.setdefault(call_id, position)
        if _a3_refused_event(event):
            self._refused.setdefault(call_id, position)
        if event.content:
            complete = event.result_status == "complete" and not _TRUNCATION.search(event.content)
            self._contents.setdefault(call_id, []).append((position, event.content, complete))
        for run in self._spawn_runs.get(call_id, ()):
            run.complete = True
        outcome = result_outcome(event)
        if outcome in {"interrupted", "rejected"}:
            self._add_event(position, outcome, event.agent_run or "main",
                            (call_id,), event.event_id)
        if user_words:
            self._add_event(position, "user_words_in_result", event.agent_run or "main",
                            (call_id,), event.event_id)

    def _observe_background_end(self, event: Any, position: int) -> None:
        call_ids: tuple[str, ...] = ()
        if event.call_id:
            self._endings.setdefault(event.call_id, (position, event.status))
            call_ids = (event.call_id,)
        self._add_event(position, "background_end", event.agent_run or "main",
                        call_ids, event.event_id)

    def _observe_message(self, event: Any, position: int, run_id: str) -> None:
        text = event.content or ""
        if (str(event.role or "").casefold() == "assistant"
                and re.match(_CLIENT_API_NOTICE, text.lstrip())):
            self._add_event(position, "api_error", run_id, (), event.event_id)
        if "enqueue_record_index" in (event.source_ref or {}):
            self._add_event(position, "queued_user_message", run_id, (), event.event_id)
        human = is_human_message(event)
        effect_unknown = message_effect_unknown(event)
        if human:
            self._add_event(position, "user_message", run_id, (), event.event_id)
        if effect_unknown:
            self._add_event(position, "external_effect_unknown", run_id, (), event.event_id)
        if (human or effect_unknown) and text.lstrip().startswith(TEAMMATE_MESSAGE_PREFIX):
            self._add_event(position, "teammate_message", run_id, (), event.event_id)

    def _add_event(
        self,
        position: int,
        kind: str,
        agent_run: str,
        call_ids: tuple[str, ...],
        event_id: str,
    ) -> None:
        self.run_events.add(RunEvent(position, kind, agent_run, call_ids, event_id))

    def _index_named_source(self, item: _Visible, adapted: AdaptedCall | None) -> None:
        """Add one registered call's command-named paths to the lazy index.

        The index is built on first use from every ``_visible`` item; calls
        registered afterwards must extend it through this same extraction so
        the invalidation set does not depend on when a graph was built.
        """
        index = self._named_source_index
        if index is None or adapted is None:
            return
        cmd = _command_text(adapted)
        if not cmd:
            return
        tokens = set(_command_path_args(cmd))
        tokens.update(_command_text_paths(cmd))
        for token in tokens:
            index.setdefault(normalize_path(token, adapted.cwd), []).append(item)

    def _register_resources(
        self, adapted: AdaptedCall, event: Any, position: int, run_id: str,
    ) -> None:
        visible = visible_call(event.call_id, position, adapted)
        evidence = visible.evidence
        self._visible[event.call_id] = visible
        self._index_named_source(visible, adapted)
        if evidence.change == FILES:
            self._file_writers.append(visible)
        elif evidence.change == UNKNOWN:
            self._unknown_writers.append(visible)
            directories = command_write_directories(_command_text(adapted)) if adapted.cwd else ()
            if directories:
                self._directory_writers.append(replace(visible, paths=tuple(
                    normalize_path(path, adapted.cwd) for path in directories)))
            paths = named_write_paths(adapted)
            if paths:
                self._named_writers.append(replace(visible, paths=paths))
        if adapted.operation == "list_files" and not adapted.request_complete:
            recorded = _signature_parameters(adapted)
            if recorded and not _recorded_undefined(recorded):
                self._listing_signatures[event.call_id] = _signature(
                    replace(adapted, request_complete=True))

        def add(
            kind: str,
            key: str,
            key_evidence: str,
            requested_range: Any = None,
            write_effect_value: str | None = None,
            write_evidence: str | None = None,
        ) -> None:
            access = ResourceAccess(
                call_id=event.call_id,
                request_at=position,
                agent_run=run_id,
                kind=kind,
                resource_key=key,
                key_evidence=key_evidence,
                requested_range=requested_range,
                write_effect=write_effect_value,
                write_evidence=write_evidence,
            )
            self.resources.add(access)
            if kind == "search" and event.call_id in self._listing_signatures:
                self.resources.add_alias(
                    f"search:{self._listing_signatures[event.call_id]}", access)
                self.resources.add_alias(
                    "search:" + json.dumps(["incomplete", event.call_id]), access)

        observation = evidence.observation
        if observation == FILE_READ:
            key_evidence = "content" if adapted.shell_read is not None else "key"
            for path, span in zip(visible.paths, visible.ranges):
                add("read", f"file:{path}", key_evidence, span)
            return
        if observation == SEARCH:
            add("search", f"search:{visible.signature}", "key")
            return
        if observation == WEB:
            add("fetch", f"web:{visible.signature}", "key")
            return
        if observation in {READ_ONLY_COMMAND, CHECK_COMMAND}:
            add("read", f"command:{visible.command_identity}", "content")
            view = command_view(_command_text(adapted)) if observation == READ_ONLY_COMMAND else None
            if view is not None:
                key = json.dumps([view[:2], adapted.cwd, adapted.path_platform])
                add("read", f"command-view:{key}", "content")
        # Sub-observation index for every command call, proven or not: each
        # compound segment and each pipeline base is an observation a later
        # call can be covered by (E4). Identity mirrors ``command_identity``.
        command = _command_text(adapted)
        if command is not None:
            segments = split_compound_segments(command)
            if len(segments) > 1:
                for segment in segments:
                    add("read", f"command-seg:{_command_identity_text(segment, adapted)}", "content")
            for segment in segments:
                base = pipeline_base_text(segment)
                if base is not None and base != segment:
                    add("read", f"command-proj:{_command_identity_text(base, adapted)}", "content")
        if observation in {READ_ONLY_COMMAND, CHECK_COMMAND}:
            return
        if evidence.change == FILES:
            effect, why = write_effect(adapted, evidence)
            for path in visible.paths:
                add("write", f"file:{path}", "key", None, effect, why)
            return
        if evidence.change == UNKNOWN:
            effect, why = write_effect(adapted, evidence)
            paths = named_write_paths(adapted)
            if paths:
                for path in paths:
                    add("write", f"file:{path}", "content", None, effect, why)
            else:
                add("write", "", "content", None, effect, why)

    # ── queries ──────────────────────────────────────────────────────────────

    def _resolved_file_paths(self, path: str) -> tuple[str, ...]:
        """The unique trace-observed absolute path ending with a cwd-less ``path``.

        Some adapters never report a shell cwd, so command reads keep relative
        paths while tool reads register absolute ones; an unambiguous suffix
        match joins them without inventing a cwd.
        """
        if not _relative(path):
            return ()
        suffix = "/" + path.removeprefix("./")
        matches = {p for item in self._visible.values() for p in item.paths
                   if not _relative(p) and p.endswith(suffix)}
        return tuple(matches) if len(matches) == 1 else ()

    def request_at(self, call_id: str) -> int | None:
        return self._request_at.get(call_id)

    def _same_batch(self, first: str, second: str) -> bool:
        """Calls sent together in one batch could not see each other's results."""
        if first == second:
            return False
        left = getattr(self.adapted.get(first), "call", None)
        right = getattr(self.adapted.get(second), "call", None)
        batch = getattr(left, "batch_id", None)
        return batch is not None and batch == getattr(right, "batch_id", None)

    def _sibling_adds_nothing(self, item: _Visible, before: int) -> bool:
        """A same-batch naming call whose result cannot carry information.

        A sibling's result is not visible at this call's request, but the
        batch's results land around the unit's own result (definition: judge
        up to and including the unit's result).  Only a sibling that failed
        with no usable result is skipped; a successful read/search/run still
        names the source under definition line 3 (casebook N2).
        """
        results = [event for _, event in self.results_of(item.call_id)]
        return bool(results) and all(
            str(getattr(event, "status", "") or "") in {"error", "failed"}
            for event in results)

    def valid_observations(
        self, call_id: str, before: int, *, states: Mapping[str, CallState] | None = None,
        check_scope: bool = False,
        unchanged_prior: str | None = None,
        view_scope: bool = False,
    ) -> list[dict[str, Any]]:
        """Earlier observations of this target, using only the registered indexes."""
        listing_repeat = settings.enabled("RQ1_P_A1_SPECSTORY_STATUS")
        pending = self._observation_call(call_id, before, listing_repeat)
        observation = pending.evidence.observation
        visible_own = self._visible.get(call_id)
        named_read_paths = (
            visible_own.paths
            if visible_own is not None
            and visible_own.evidence.observation == FILE_READ
            else ())
        unknown_writers = self._unknown_writers
        if named_read_paths:
            # An unknown-effect command only invalidates evidence of a source
            # its own record names; a call touching nothing provable stays
            # free, while writes, compaction and user changes still bar.
            unknown_paths = {}
            for writer in unknown_writers:
                adapted = self.adapted[writer.call_id]
                cmd = _command_text(adapted)
                if cmd:
                    tokens = set(_command_path_args(cmd))
                    tokens.update(_command_text_paths(cmd))
                    unknown_paths[writer.call_id] = tuple(
                        normalize_path(token, adapted.cwd) for token in tokens)
                else:
                    unknown_paths[writer.call_id] = writer.paths
            unknown_writers = [
                writer for writer in unknown_writers
                if not (self._same_batch(writer.call_id, call_id)
                        and self._sibling_adds_nothing(writer, before))
                and any(may_be_same_file(named, path)
                        for named in unknown_paths[writer.call_id]
                        for path in named_read_paths)]
        pending_view = (command_view(_command_text(self.adapted[call_id]))
                        if view_scope and observation == READ_ONLY_COMMAND else None)
        if observation is None:
            return []
        moving = (observation in {READ_ONLY_COMMAND, CHECK_COMMAND}
                  and settings.enabled("RQ1_A1_CLOCK_BOUND"))
        if moving and _clock_bound(_command_text(self.adapted[call_id])):
            # The answer names a wall-clock-relative window; a repeat asks a
            # fresh question, not the same already-known one.
            return []
        remote = moving and _remote_bound(_command_text(self.adapted[call_id]))
        if states is None:
            states = self.call_states(before)

        def _write_no_effect(writer) -> bool:
            """A failed result that proves the call wrote nothing."""
            state = states.get(writer.call_id)
            if state is None or state.status != "error":
                return False
            receipts = self.results_of(writer.call_id, before)
            if not receipts:
                return False
            command = _command_text(self.adapted[writer.call_id]) or ""
            is_patch = "apply_patch" in command or writer.operation == "patch"
            # Concrete fix (to generalise): an export may record a failed
            # native edit/write as an empty (``null``) result.  A failed
            # native write did not change the file (definition line 3), so it
            # must not invalidate an earlier read; the text patterns below
            # cannot fire when the export carries no text at all.
            if (self.adapted[writer.call_id].tool_action.tool_name
                    in {"Edit", "MultiEdit", "Write", "NotebookEdit"}
                    and not any((getattr(event, "content", "") or "").strip()
                                for _, event in receipts)):
                return True
            return any(
                tool_write_no_effect(event.content or "")
                or (is_patch
                    and _PATCH_FAILED_WRITE.search(event.content or ""))
                for _, event in receipts)

        unknown_writers = [w for w in unknown_writers if not _write_no_effect(w)]
        # A package install only publishes built artifacts outside the checked
        # sources; it is not evidence of a source change.
        unknown_writers = [w for w in unknown_writers
                           if not _PACKAGE_INSTALL.match(
                               _command_text(self.adapted[w.call_id]) or "")]
        file_writers = [w for w in self._file_writers if not _write_no_effect(w)]
        directory_writers = [w for w in self._directory_writers if not _write_no_effect(w)]
        readonly_repeat = settings.enabled("RQ1_A3_READONLY_REPEAT")
        web_turn = settings.enabled("RQ1_A3_WEB_TURN") and observation == WEB
        pure_computation = pending.operation == "pure_computation"
        reset_kinds = ["full_compaction", "user_message", "user_words_in_result",
                       "unbound_user_words_in_result"]
        if pure_computation:
            reset_kinds.remove("full_compaction")
        else:
            reset_kinds.append("external_effect_unknown")
        if readonly_repeat:
            reset_kinds.append("a3_user_words_in_result")
        teammates = ({item.position for item in self.run_events.events("teammate_message", before)}
                     if web_turn else set())
        last_reset = max((item.position for item in self.run_events.events(reset_kinds, before)
                          if item.kind not in {"user_message", "external_effect_unknown"}
                          or item.position not in teammates), default=-1)
        trimmed_at = {}
        for item in (() if pure_computation else self.run_events.events("partial_compaction", before)):
            for owner in item.call_ids:
                trimmed_at[owner] = item.position

        def rejected(owner: str) -> bool:
            return (self.adapted[owner].tool_action.tool_name in {
                "Edit", "MultiEdit", "Write", "NotebookEdit"}
                and self._validation_rejected.get(owner, before) < before)

        def refused(owner: str) -> bool:
            return readonly_repeat and self._refused.get(owner, before) < before

        def invalidating(item: _Visible) -> bool:
            if pure_computation:
                return False
            if item.call_id == call_id or rejected(item.call_id) or refused(item.call_id):
                return False
            if (check_scope and observation == CHECK_COMMAND and item.paths
                    and item.evidence.change == FILES
                    and all(path.casefold().endswith(('.md', '.rst')) for path in item.paths)):
                command = _command_text(self.adapted[call_id]) or ""
                if ('pytest' in command and '--doctest' not in command
                        and not any(path.rsplit('/', 1)[-1] in command for path in item.paths)):
                    return False
            if (check_scope and observation == CHECK_COMMAND and not item.paths
                    and item.evidence.change == UNKNOWN):
                # 11-18: the same documentation exception for a shell redirection
                # (``cat > notes.md << 'EOF'``) whose only targets are .md/.rst.
                owner = self.adapted[item.call_id]
                doc_targets = _doc_only_shell_write_targets(_command_text(owner), owner.cwd)
                command = _command_text(self.adapted[call_id]) or ""
                if (doc_targets and 'pytest' in command and '--doctest' not in command
                        and not any(path.rsplit('/', 1)[-1] in command for path in doc_targets)):
                    return False
            if item.operation in {'file_write', 'file_edit'} or (
                    item.operation == 'patch'
                    and settings.enabled("RQ1_A1_NOEFFECT_WRITE")):
                receipt = self.results_of(item.call_id, before)
                state = states.get(item.call_id)
                if (len(receipt) == 1 and state is not None
                        and state.status == 'error' and not state.background
                        and state.execution_ended_at is not None
                        and tool_write_no_effect(receipt[0][1].content)):
                    return False
            return not (pending.operation == "list_files" and listing_repeat and (
                self.adapted[item.call_id].operation == "file_edit"
                or item.evidence.observation == CHECK_COMMAND))

        unknown_end = bisect.bisect_left(unknown_writers, before, key=lambda item: item.request_at)
        latest_unknown = _latest_end_excluding([
            (end_of(states.get(item.call_id)), item.call_id)
            for item in unknown_writers[:unknown_end] if invalidating(item)])
        writer_end = bisect.bisect_left(file_writers, before, key=lambda item: item.request_at)
        writers = [(end_of(states.get(item.call_id)), item.call_id, item.paths)
                   for item in file_writers[:writer_end] if invalidating(item)]
        latest_writer = _latest_end_excluding([(end, owner) for end, owner, _ in writers])
        read_required = []
        for owner, position in self._read_required.items():
            item = self._visible.get(owner)
            if (position >= before or item is None or item.request_at >= before
                    or not rejected(owner) or refused(owner)):
                continue
            adapted = self.adapted[owner]
            parameters = _mapping(adapted.parameters)
            target = parameters.get("file_path") or parameters.get("notebook_path")
            paths = item.paths or ((normalize_path(target, adapted.cwd),)
                                  if isinstance(target, str) and target else ())
            read_required.append((end_of(states.get(owner)), owner, paths))

        pending_paths = set(pending.paths)
        if observation == FILE_READ:
            pending_paths.update(path for original in pending.paths
                                 for path in self._resolved_file_paths(original))
        scope = None
        if settings.enabled("RQ1_A1_SCOPE_BARRIER"):
            if observation in {FILE_READ, SEARCH}:
                scope = frozenset(pending_paths)
            elif observation in {READ_ONLY_COMMAND, CHECK_COMMAND}:
                command = _command_text(self.adapted[call_id])
                if command is not None:
                    scope = _command_scope(command, self.adapted[call_id])
            else:
                scope = frozenset(pending.paths)

        proven_touch = settings.enabled("RQ1_A1_PROVEN_TOUCH")
        dir_blind = _empty_dir_blind(observation, _command_text(self.adapted[call_id]))
        proven_targets = pending_paths
        if (proven_touch and not proven_targets and observation == SEARCH
                and settings.enabled("RQ1_A1_SEARCH_ROOTS")):
            # A pathless search still enumerates a root: its explicit
            # directory parameters, the literal prefix of a file-glob
            # parameter, or its cwd.  A writer reaching inside provably
            # changes what the search would list.
            proven_targets = _search_root_targets(self.adapted[call_id])
        if (proven_touch and not proven_targets
                and observation in {READ_ONLY_COMMAND, CHECK_COMMAND}
                and scope is not None):
            # What a command observation provably reads.  A read-only command
            # reads the path operands it names, or its scope as a whole when
            # it names none.  A check exercises the whole worktree it runs
            # in, so its scope already is the observed resource.
            if observation == READ_ONLY_COMMAND:
                own = self.adapted[call_id]
                proven_targets = frozenset(
                    normalize_path(token, own.cwd)
                    for token in _command_path_args(_command_text(own))) or scope
            else:
                proven_targets = scope

        def write_paths_named(writer) -> frozenset[str]:
            """Paths a writer provably mutates, under its own cwd.

            A read-only-shaped shell command proves no mutation at all and
            yields ``()``; a mutation-shaped one yields its write targets
            plus path operands, or the whole cwd when the mutation names
            nothing (repo-state verbs like ``git push``/``git commit``).
            """
            adapted = self.adapted[writer.call_id]
            command = _command_text(adapted)
            if command is None:
                return frozenset(writer.paths)
            targets = set(_command_write_targets(command, adapted.cwd))
            if settings.enabled("RQ1_A1_SCRIPT_WRITES"):
                # A heredoc interpreter body's write-position literals are
                # proven write targets the command line itself never names.
                targets.update(_script_body_write_paths(command, adapted.cwd))
            # 11-18: files the command's own output (or its polled session)
            # reports it reformatted are written, whatever its shape.
            targets.update(self._reported_write_paths(writer.call_id, before))
            if not _command_mutates(command):
                return frozenset(targets)
            if dir_blind and not _mutates_beyond_mkdir(command):
                # 11-18: the only mutation is mkdir, which this observation
                # cannot see; its operands are not paths it rewrites.
                return frozenset(targets)
            if not _command_ref_only(command):
                targets.update(normalize_path(token, adapted.cwd)
                               for token in _command_path_args(command))
            return frozenset(targets)

        def touches_scope(writer) -> bool:
            """Whether an intervening writer provably reaches the observed scope."""
            if not scope:
                return False
            adapted = self.adapted[writer.call_id]
            if _command_text(adapted) is None and not writer.paths:
                tool = (adapted.tool_action.tool_name or "").casefold()
                if tool.startswith(("browser", "web")):
                    # A remote-only actor cannot reach the local scope.
                    return False
                # A non-shell call with no registered targets cannot be
                # proven outside the scope; stay conservative like before.
                return True
            paths = write_paths_named(writer)
            destructive = _SCOPE_DESTRUCTIVE.search(
                _QUOTED_ARG.sub(" ", _command_text(adapted) or "")) is not None
            for written in paths:
                for root in scope:
                    if (may_be_same_file(written, root)
                            or written.startswith(root + "/")):
                        return True
                    if root.startswith(written + "/"):
                        # An ancestor operand only reaches the observed file
                        # when the verb rewrites existing files underneath
                        # (rm/mv/checkout); staging or install verbs do not.
                        if destructive or observation != FILE_READ:
                            return True
            command = _command_text(adapted)
            if command is None or not _command_mutates(command) or paths:
                return False
            if dir_blind and not _mutates_beyond_mkdir(command):
                return False
            own = normalize_path(adapted.cwd, None) if adapted.cwd else None
            if observation != READ_ONLY_COMMAND:
                # A repo-state mutation naming nothing proves nothing about
                # the content of a file or the files a check exercises.
                return False
            env_root = _env_pkg_root(command, adapted.cwd)
            if env_root is not None:
                # Package installs write the interpreter env; only an env
                # root overlapping the observed scope is a barrier.
                return bool(env_root) and any(
                    may_be_same_file(env_root, root)
                    or env_root.startswith(root + "/")
                    or root.startswith(env_root + "/")
                    for root in scope)
            # A repo-state mutation naming nothing (git push/commit) rewrites
            # what a cwd-scoped query observes, including one run in a
            # subdirectory of that scope.  An unresolvable writer cwd cannot
            # prove it ran elsewhere.
            return (own is None
                    or any(may_be_same_file(own, root)
                           or own.startswith(root + "/")
                           for root in scope))

        def proven_reach(writer) -> bool:
            # A barrier must prove it mutates a resource the pending
            # observation itself reads: the read path for a file read, a
            # read-only command's own path operands or its scope when it
            # names none, or a check's whole worktree scope.  What stays
            # free is what names nothing provable: opaque calls, ref-only
            # verbs, and exec bodies with no write target.
            if not proven_targets:
                return False
            adapted = self.adapted[writer.call_id]
            if _command_text(adapted) is None and not writer.paths:
                return False
            command = _command_text(adapted)
            destructive = _SCOPE_DESTRUCTIVE.search(
                _QUOTED_ARG.sub(" ", command or "")) is not None
            written = write_paths_named(writer)
            if (observation == READ_ONLY_COMMAND and command is not None
                    and _command_mutates(command)
                    and _command_ref_only(command)):
                # Index-only verbs still rewrite what an index-reading
                # query (status/ls-files/diff --cached) observes at the
                # paths they stage.
                written = frozenset(set(written) | {
                    normalize_path(token, adapted.cwd)
                    for token in _command_path_args(command)})
            for w in written:
                for path in proven_targets:
                    if (may_be_same_file(w, path)
                            or w.startswith(path + "/")):
                        return True
                    if path.startswith(w + "/") and (
                            destructive or observation != FILE_READ):
                        return True
            env_root = _env_pkg_root(command, adapted.cwd)
            if env_root:
                # A package mutation provably writes inside the resolved
                # interpreter env; an env-scoped observation it overlaps is
                # voided even though the command names no files.
                for path in proven_targets:
                    if (may_be_same_file(env_root, path)
                            or env_root.startswith(path + "/")
                            or path.startswith(env_root + "/")):
                        return True
            if (not written and env_root is None and command is not None
                    and observation == READ_ONLY_COMMAND
                    and _SCOPE_GIT_MUTATION.search(
                        _QUOTED_ARG.sub(" ", command))):
                # A repo-state verb naming no files still rewrites what a
                # worktree-state query reads (status/diff/log); an opaque
                # exec like ``node -e`` proves nothing and stays free.
                own = normalize_path(adapted.cwd, None) if adapted.cwd else None
                return (own is None
                        or any(may_be_same_file(own, path)
                               or own.startswith(path + "/")
                               for path in proven_targets))
            return False

        active_logs = {path for path in pending_paths if any(
            position < before and (states.get(owner) is None
                                  or states[owner].execution_ended_at is None)
            for position, owner, _event_id in self._log_producers.get(path, ()))}
        if observation == FILE_READ:
            keys = [f"file:{path}" for path in pending_paths]
        else:
            prefix = {SEARCH: "search", WEB: "web", READ_ONLY_COMMAND: "command",
                      CHECK_COMMAND: "command"}[observation]
            if observation in {READ_ONLY_COMMAND, CHECK_COMMAND}:
                signature, base = pending.command_identity, pending.command_filter_base
            else:
                signature, base = pending.signature, pending.filter_base
            keys = [f"{prefix}:{signature}"]
            if base is not None:
                keys.append(f"{prefix}:{base}")
            if pending_view is not None:
                adapted = self.adapted[call_id]
                view_key = json.dumps([pending_view[:2], adapted.cwd, adapted.path_platform])
                keys.append(f"command-view:{view_key}")
        candidates = {}
        for key in keys:
            for access in self.resources.accesses(key, before):
                if access.kind not in {"read", "search", "fetch"}:
                    continue
                item = self._observation_call(access.call_id, access.request_at, listing_repeat)
                candidates[item.call_id] = item
        if observation == FILE_READ and settings.enabled("RQ1_A1_FIND_READ"):
            # A deferred traversal read registers no file: accesses, so it
            # joins the candidate pool on its own observation kind.
            for item in self._visible.values():
                if (item.evidence.observation == FILE_READ and not item.paths
                        and item.call_id != call_id and item.request_at < before):
                    candidates.setdefault(item.call_id, item)

        found = []
        for item in sorted(candidates.values(), key=lambda item: item.request_at):
            if item.call_id == call_id or item.evidence.observation != observation:
                continue
            if observation == FILE_READ:
                item_spans = list(zip(item.paths, item.ranges))
                if item_spans:
                    if not pending_paths.intersection(item.paths):
                        continue
                else:
                    if not settings.enabled("RQ1_A1_FIND_READ"):
                        continue
                    item_spans = self._find_read_spans(item.call_id, before)
                    if not any(any(may_be_same_file(path, wanted)
                                   for wanted in pending_paths)
                               for path, _span in item_spans):
                        continue
            elif observation in {READ_ONLY_COMMAND, CHECK_COMMAND}:
                if (item.command_identity != pending.command_identity
                        and item.command_identity != pending.command_filter_base
                        and not (pending_view is not None and self._view_result_covered(item.call_id, call_id))):
                    continue
                if remote and item.command_identity == pending.command_identity:
                    continue
            elif item.signature != pending.signature and item.signature != pending.filter_base:
                continue
            state = states.get(item.call_id)
            if (state is None or state.background
                    or state.execution_ended_at is None or state.execution_ended_at >= before
                    or (state.status != "success" and not (
                        settings.enabled("RQ1_A1_UNKNOWN_STATE")
                        and state.status == "unknown"
                        and self._prior_proven_complete(item.call_id, before)))):
                continue
            start = item.request_at
            if last_reset > start or trimmed_at.get(item.call_id, -1) > start:
                continue
            confirmed = latest_unknown(item.call_id) > start
            if (confirmed and check_scope and observation == CHECK_COMMAND
                    and not any(writer.request_at > start and writer.call_id != item.call_id
                                and invalidating(writer)
                                and (scope is None or touches_scope(writer))
                                for writer in unknown_writers[:unknown_end])):
                # A pre-existing task is not a new intervening mutation. This
                # path is used only by repeated_check, which still requires
                # two complete, identical typed test outcomes below.
                confirmed = False
            if confirmed:
                from src.engine.detection.redundancy.result_comparison import same_read_result

                def confirmed_same_result() -> bool:
                    if (check_scope and observation == CHECK_COMMAND
                            and settings.enabled("RQ1_A1_CHECK_STABLE")):
                        from src.engine.semantics.check_results import stable_check_result
                        earlier_events = [e for _, e in self.results_of(item.call_id, before)]
                        own_events = [e for _, e in self.results_of(call_id)]
                        if (not earlier_events or not own_events
                                or any(event.status != "success"
                                       or event.result_status != "complete"
                                       or not event.content
                                       or _TRUNCATION.search(event.content)
                                       for event in earlier_events + own_events)):
                            return False
                        left = [stable_check_result(event.content) for event in earlier_events]
                        right = [stable_check_result(event.content) for event in own_events]
                        return left == right and all(left)
                    earlier_events = [event for _, event in self.results_of(item.call_id, before)]
                    own_events = [event for _, event in self.results_of(call_id)]
                    earlier_ranges = ({path: list(span) if span else None
                                       for path, span in item_spans}
                                      if observation == FILE_READ else None)
                    own_ranges = ({path: list(span) if span else None
                                   for path, span in zip(pending.paths, pending.ranges)}
                                  if observation == FILE_READ else None)
                    if (observation == FILE_READ
                            and settings.enabled("RQ1_A1_CONFIRM_PATHS")
                            and earlier_ranges and own_ranges
                            and (len(earlier_ranges) != 1 or len(own_ranges) != 1)):
                        from src.engine.detection.redundancy.result_comparison import same_read_paths
                        return same_read_paths(
                            earlier_events, own_events, earlier_ranges, own_ranges,
                            earlier_command=_command_text(self.adapted[item.call_id]),
                            own_command=_command_text(self.adapted[call_id]),
                        )
                    return same_read_result(
                        earlier_events, own_events, earlier_ranges, own_ranges,
                        earlier_command=_command_text(self.adapted[item.call_id]),
                        own_command=_command_text(self.adapted[call_id]),
                    )

                def named_writer_blocks(writer) -> bool:
                    end = end_of(states.get(writer.call_id))
                    if end <= start or (end == math.inf
                                        and writer.request_at <= start):
                        # A mutation launched before the prior read and still
                        # running raced both observations symmetrically; it is
                        # not an intervening change.
                        return False
                    if scope is not None:
                        return (proven_reach(writer) if proven_touch
                                else touches_scope(writer))
                    if observation == FILE_READ:
                        return any(
                            may_be_same_file(written, path)
                            for written in writer.paths for path in pending.paths)
                    if end < math.inf:
                        return True
                    # A still-running write cannot be proven inside the window,
                    # but it can race what the observation reads: its target
                    # under the command's cwd (e.g. a new log file) or one of
                    # the paths it names.
                    if any(may_be_same_file(written, path)
                           for written in writer.paths for path in pending.paths):
                        return True
                    cwd = self.adapted[call_id].cwd
                    directory = normalize_path(cwd, None) if cwd else None
                    return bool(directory) and any(
                        may_be_same_file(written, directory)
                        or written.startswith(directory + "/")
                        for written in writer.paths)

                def writer_may_touch_read() -> bool:
                    if scope is not None:
                        def names_pending(writer) -> bool:
                            # An unregistered writer may still mutate: when its
                            # command line takes a scoped file as an operand
                            # (py_compile, lint --fix, ad-hoc scripts) the
                            # earlier coverage can no longer be trusted.
                            if not settings.enabled("RQ1_A1_WRITER_PATH") or writer.paths:
                                return False
                            adapted = self.adapted[writer.call_id]
                            command = _command_text(adapted)
                            if not command:
                                return False
                            targets = proven_targets if proven_touch else scope
                            return any(
                                may_be_same_file(
                                    normalize_path(token, adapted.cwd), path)
                                for token in _command_path_args(command)
                                for path in targets)

                        return any(
                            invalidating(writer)
                            and writer.call_id not in {item.call_id, call_id}
                            and end_of(states.get(writer.call_id)) > start
                            and not (writer.request_at <= start
                                     and end_of(states.get(writer.call_id))
                                     == math.inf)
                            and ((proven_reach(writer) if proven_touch
                                  else touches_scope(writer))
                                 or names_pending(writer))
                            for writer in unknown_writers[:unknown_end])
                    if not settings.enabled("RQ1_A1_WRITER_PATH"):
                        return False
                    tokens = _command_read_path_tokens(
                        _command_text(self.adapted[call_id]))
                    if not tokens:
                        return False
                    for writer in unknown_writers[:unknown_end]:
                        if (not invalidating(writer)
                                or writer.call_id in {item.call_id, call_id}
                                or end_of(states.get(writer.call_id)) <= start):
                            continue
                        text = str(self.adapted[writer.call_id].parameters or "")
                        if any(token in text for token in tokens):
                            return True
                    return False

                if (not settings.enabled("RQ1_A1_NAMED_NO_BLOCK")
                        and any(writer.request_at < before and writer.call_id != item.call_id
                       and invalidating(writer) and named_writer_blocks(writer)
                       for writer in self._named_writers)):
                    continue
                if (item.call_id != unchanged_prior
                        and not (pending_view is not None and self._view_result_covered(item.call_id, call_id))
                        and (observation not in {FILE_READ, SEARCH} and pending.operation != "shell_command"
                        or not confirmed_same_result() or writer_may_touch_read())):
                    continue
            if observation not in {FILE_READ, WEB}:
                if scope is not None:
                    if any(end > start
                           and (proven_reach(self._visible[owner])
                                if proven_touch
                                else touches_scope(self._visible[owner]))
                           for end, owner, _paths in writers):
                        continue
                elif latest_writer(item.call_id) > start:
                    continue
            history = self._contents.get(item.call_id, ())
            end = bisect.bisect_left(history, before, key=lambda entry: entry[0])
            content, complete = history[end - 1][1:] if end else (None, False)
            truncated = not complete
            entry = {"call_id": item.call_id, "truncated": truncated}
            if confirmed:
                entry["result_confirmed"] = True
            if observation in {READ_ONLY_COMMAND, CHECK_COMMAND}:
                appended = (item.command_identity != pending.command_identity
                            and not (pending_view is not None and self._view_result_covered(item.call_id, call_id)))
            else:
                appended = observation != FILE_READ and item.signature != pending.signature
            if appended:
                if truncated:
                    continue
                entry["appended_filter"] = True
            if observation == FILE_READ:
                deferred = not item.paths
                still_valid = [
                    (path, span) for path, span in item_spans
                    if path in pending_paths and path not in active_logs and not any(
                        writer.request_at < before and writer.call_id != item.call_id
                        and invalidating(writer) and end_of(states.get(writer.call_id)) > start
                        and any(may_be_same_file(path[:len(directory)], directory)
                                and (len(path) == len(directory) or path[len(directory):].startswith('/'))
                                for directory in writer.paths)
                        for writer in directory_writers) and not any(
                        end > start and owner != item.call_id
                        and any(may_be_same_file(written, path) for written in written_paths)
                        for end, owner, written_paths in writers + read_required)
                ]
                if not still_valid:
                    continue
                ranges = {}
                range_segments = []
                for path, span in still_valid:
                    if deferred:
                        # A traversal-decoded span is itself the proven
                        # range: its lines were literally in the output.
                        ranges[path] = list(span) if span else None
                        range_segments.append([path, ranges[path]])
                        continue
                    capped = bool(_READ_TRUNCATION.search(content or ""))
                    if span is None or truncated and not capped:
                        ranges[path] = None
                    elif capped:
                        ranges[path] = _shown_range(span, content)
                    elif item.numbered:
                        proven = numbered_output_range(content)
                        ranges[path] = list(proven) if proven else None
                    else:
                        ranges[path] = _shown_range(span, content)
                    range_segments.append([path, ranges[path]])
                entry["ranges"] = ranges
                if len(ranges) != len(range_segments):
                    entry["range_segments"] = range_segments
                if any(span is not None for span in ranges.values()):
                    entry["truncated"] = False
                if (settings.enabled("RQ1_A1_ECHO_COVER")
                        and pending.operation == "file_read"
                        and not any(span is not None for span in ranges.values())):
                    from src.engine.detection.redundancy.result_comparison import result_covers
                    if result_covers(
                            [event for _, event in self.results_of(item.call_id, before)],
                            [event for _, event in self.results_of(call_id)]):
                        # The earlier result already shows everything this
                        # read returns (an unnumbered tail or a full echo).
                        entry["echo_covers"] = True
            found.append(entry)
        if named_read_paths and found:
            # A command naming this source invalidates what an earlier
            # observation of it showed, even when the command only reads,
            # runs or fails (casebook N2).  A sibling sent in the same batch
            # could not be seen by this call and is skipped.  Distinct
            # directories sharing a basename do not mix: operands are
            # normalized under each call's own cwd.
            index = self._named_source_index
            if index is None:
                index = {}
                self._named_source_index = index
                for item in self._visible.values():
                    self._index_named_source(item, self.adapted.get(item.call_id))
            named_at = []
            for key, items in index.items():
                if not any(may_be_same_file(key, path) for path in named_read_paths):
                    continue
                for item in items:
                    if item.call_id == call_id or item.request_at >= before:
                        continue
                    # A sibling sent in the same batch was not visible to this
                    # call; when it failed with no usable result, its naming
                    # adds nothing.  A successful read/search/run still names
                    # the source (definition line 3, casebook N2).
                    if (self._same_batch(item.call_id, call_id)
                            and self._sibling_adds_nothing(item, before)):
                        continue
                    named_at.append(item.request_at)
            if named_at:
                found = [
                    entry for entry in found
                    if not any(self._visible[entry["call_id"]].request_at < at
                               for at in named_at)
                ]
        return found

    def _find_read_spans(self, call_id: str, before: int) -> list:
        """Deferred ``find -print -exec`` coverage decoded from the result.

        The traversal names no file on its command line; its ``-print``
        section boundaries inside the result identify each file.  A bounded
        exec (``sed -n 'a,bp'``) registers its declared span — a shorter
        section proves the file ends there, matching ``_shown_range`` — and
        an unbounded one registers the shown span.  Anything short of one
        complete untruncated result abstains.
        """
        from src.engine.detection.redundancy.result_comparison import result_body
        from src.engine.semantics.read_coverage import find_path_lines
        from src.engine.semantics.shell import find_read

        adapted = self.adapted.get(call_id)
        results = [event for _, event in self.results_of(call_id, before)]
        if adapted is None or len(results) != 1:
            return []
        event = results[0]
        if (event.status != "success" or event.result_status != "complete"
                or not event.content or _TRUNCATION.search(event.content)):
            return []
        command = _command_text(adapted)
        found = find_read(command)
        decoded = find_path_lines(command, result_body(event.content))
        if found is None or not decoded:
            return []
        _directories, target = found
        return [(normalize_path(path, adapted.cwd),
                 [target.start, target.end] if target.end is not None
                 else [target.start, max(lines)])
                for path, lines in decoded.items() if lines]

    def echo_cover_prior(self, call_id: str, before: int) -> str | None:
        """Latest earlier call whose result already shows this read's result.

        A write or command whose complete result echoes the file's state is
        itself an observation of that state; an immediately following read
        of the same file adds nothing. Only an earlier call on the same
        path with no other call in between qualifies.
        """
        if not settings.enabled("RQ1_A1_ECHO_COVER") or before is None:
            return None
        item = self._visible.get(call_id)
        if item is None or item.evidence.observation != FILE_READ:
            return None
        own = [event for _, event in self.results_of(call_id)]
        if not own:
            return None
        wanted = set(item.paths)
        if not wanted:
            return None
        from src.engine.detection.redundancy.result_comparison import result_covers
        basenames = {path.rsplit("/", 1)[-1] for path in wanted}
        latest = None
        for cand in self._visible.values():
            if cand.call_id == call_id or cand.request_at >= before:
                continue
            if not any(may_be_same_file(have, path)
                       for have in cand.paths for path in wanted):
                # No registered path: the call still observed the file when
                # its own result names it (e.g. an updater echoing the file).
                texts = [event.content or ""
                         for _, event in self.results_of(cand.call_id, before)]
                if not any(name in text for name in basenames for text in texts):
                    continue
            if latest is None or cand.request_at > latest.request_at:
                latest = cand
        if (latest is None
                or any(other.call_id != latest.call_id and other.call_id != call_id
                       and latest.request_at < other.request_at < before
                       for other in self._visible.values())):
            return None
        reset_kinds = ["full_compaction", "user_message", "user_words_in_result",
                       "unbound_user_words_in_result", "external_effect_unknown"]
        last_reset = max((ev.position for ev in self.run_events.events(reset_kinds, before)),
                         default=-1)
        if latest.request_at <= last_reset:
            return None
        if result_covers([event for _, event in self.results_of(latest.call_id, before)],
                         own):
            # fix1126-d (attr-pri4 P4-14): the prior result must also cover
            # the requested range, not just share some lines at the boundary.
            from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

            if not fixes_1126d.echo_range_ok(self, call_id, latest.call_id):
                return None
            return latest.call_id
        return None

    def constant_query_prior(self, call_id: str) -> dict | None:
        """Earlier success of a constant query already decides the repeat.

        A query that names no mutable source (``SELECT 1`` — no ``FROM``)
        cannot produce a different answer, so a prior success at the same
        command is the whole observation; a missing logged payload loses
        nothing. Reset boundaries still apply: a user turn asks afresh.
        """
        if not settings.enabled("RQ1_A1_CONST_QUERY"):
            return None
        item = self._visible.get(call_id)
        adapted = self.adapted.get(call_id)
        if (item is None or adapted is None
                or item.evidence.observation != READ_ONLY_COMMAND):
            return None
        texts = _constant_query_texts(adapted)
        if not texts or any(_SQL_FROM.search(text) for text in texts):
            return None
        state = self.call_state(call_id)
        if (state is None or state.status != 'success'
                or state.execution_ended_at is None or state.background):
            return None
        before = item.request_at
        reset_kinds = ["full_compaction", "user_message", "user_words_in_result",
                       "unbound_user_words_in_result", "external_effect_unknown"]
        last_reset = max((ev.position for ev in self.run_events.events(reset_kinds, before)),
                         default=-1)
        latest = None
        for cand in self._visible.values():
            if (cand.call_id == call_id or cand.request_at >= before
                    or cand.request_at <= last_reset
                    or cand.command_identity != item.command_identity):
                continue
            prior_state = self.call_state(cand.call_id, before)
            if (prior_state is None or prior_state.status != 'success'
                    or prior_state.execution_ended_at is None):
                continue
            if latest is None or cand.request_at > latest.request_at:
                latest = cand
        if latest is None:
            return None
        return {'call_id': latest.call_id,
                'result_events': [e.event_id for _, e in
                                  self.results_of(latest.call_id, before)],
                'current_result_events': [e.event_id for _, e in
                                          self.results_of(call_id)]}

    def repeated_path_segments(self, call_id: str) -> list | None:
        """Preserve disjoint requests that the legacy path-to-range map collapses."""
        item = self._visible.get(call_id)
        if item is None or len(set(item.paths)) == len(item.paths):
            return None
        return [[path, list(span) if span else None]
                for path, span in zip(item.paths, item.ranges)]

    def unchanged_read(self, call_id: str) -> dict | None:
        """Native unchanged-version receipt tied to the latest exact visible read.

        The placeholder is not file content. It confirms only the referenced
        observation; resets, named writes and live log producers still apply.
        """
        item = self._visible.get(call_id)
        adapted = self.adapted.get(call_id)
        state = self.call_state(call_id)
        own = self.results_of(call_id)
        if (item is None or adapted is None or not adapted.request_complete
                or item.evidence.observation != FILE_READ or len(item.paths) != 1
                or adapted.tool_action.tool_name != 'Read'
                or state is None or state.status != 'success' or state.background
                or state.execution_ended_at is None or len(own) != 1):
            return None
        event = own[0][1]
        if (event.status != 'success' or event.result_status != 'complete'
                or (event.source_ref.get('result_view') or {}).get('state') != 'placeholder'
                or not _UNCHANGED_STUB.match(event.content or '')
                or _TRUNCATION.search(event.content or '')):
            return None
        before = item.request_at
        candidates = [self._visible[access.call_id]
                      for access in self.resources.accesses(f'file:{item.paths[0]}', before)
                      if access.kind == 'read' and access.call_id != call_id
                      and access.call_id in self._visible]
        if not candidates:
            return None
        prior = max(candidates, key=lambda candidate: candidate.request_at)
        if (prior.signature != item.signature or prior.paths != item.paths
                or prior.ranges != item.ranges
                or self.adapted[prior.call_id].tool_action.tool_name != 'Read'):
            return None
        earlier = self.results_of(prior.call_id, before)
        if (not earlier or any(result.status != 'success' or result.result_status != 'complete'
                or not result.content or _TRUNCATION.search(result.content)
                or _UNCHANGED_STUB.match(result.content) for _, result in earlier)):
            return None
        entries = self.valid_observations(call_id, before, unchanged_prior=prior.call_id)
        if not any(entry['call_id'] == prior.call_id and not entry['truncated']
                   and all(entry.get('ranges', {}).values()) for entry in entries):
            return None
        span = item.ranges[0]
        if span is None or not isinstance(span[0], int):
            return None
        if span[1] is not None and span[1] - span[0] + 1 <= 5:
            if not any(extent.get('whole_file') for extent in self.read_extents(prior.call_id, before).values()):
                return None
        return {'call_id': prior.call_id,
                'result_events': [result.event_id for _, result in earlier],
                'current_result_events': [event.event_id]}

    def _prior_proven_complete(self, call_id: str, before: int) -> bool:
        """Every recorded result arrived complete with content: the export
        left the call state ``unknown`` only because no status was recorded.
        A mixed success/error history still counts as unknown and fails here."""
        results = self.results_of(call_id, before)
        item = self._visible.get(call_id)
        spans = (item.ranges or ()) if item is not None and item.evidence.observation == FILE_READ else ()

        def shown(event) -> bool:
            if not _TRUNCATION.search(event.content):
                return True
            # 11-18: a file read the export cut short still completed with content; it is usable
            # when the lines it shows are provable (only those lines are then credited).
            return len(spans) == 1 and spans[0] is not None and _shown_range(spans[0], event.content) is not None

        return bool(results) and all(
            event.status != "error" and event.result_status == "complete"
            and event.content and shown(event)
            for _, event in results)

    def _observation_call(self, call_id: str, before: int, listing_repeat: bool) -> _Visible:
        item = self._visible.get(call_id)
        if item is None:
            return visible_call(call_id, before, self.adapted[call_id])
        signature = self._listing_signatures.get(call_id)
        if signature is not None:
            return replace(item, signature=signature if listing_repeat
                           else json.dumps(["incomplete", call_id]))
        return item

    def repeated_command_view(self, call_id: str) -> dict | None:
        item = self._visible.get(call_id)
        if item is None or item.evidence.observation not in {
                READ_ONLY_COMMAND, FILE_READ}:
            return None
        if command_view(_command_text(self.adapted[call_id])) is None:
            return None
        entries = self.valid_observations(call_id, item.request_at, view_scope=True)
        for entry in reversed(entries):
            prior = entry['call_id']
            if not self._view_result_covered(prior, call_id):
                continue
            return {'call_id': prior,
                    'result_events': [e.event_id for _, e in self.results_of(prior, item.request_at)],
                    'current_result_events': [e.event_id for _, e in self.results_of(call_id)]}
        return None

    def _view_result_covered(self, earlier_id: str, call_id: str) -> bool:
        from src.engine.detection.redundancy.result_comparison import result_body

        prior, current = self.adapted[earlier_id], self.adapted[call_id]
        if (not prior.request_complete or not current.request_complete
                or (prior.cwd, prior.path_platform) != (current.cwd, current.path_platform)):
            return False
        views = [command_view(_command_text(adapted)) for adapted in [prior, current]]
        if not all(views):
            return False
        bodies = []
        before = self.request_at(call_id)
        for owner, cutoff in [(earlier_id, before), (call_id, None)]:
            state = self.call_state(owner, cutoff)
            results = self.results_of(owner, cutoff)
            if (state is None or state.status != 'success' or state.execution_ended_at is None
                    or len(results) != 1):
                return False
            event = results[0][1]
            if (event.status != 'success' or event.result_status != 'complete'
                    or not event.content or _TRUNCATION.search(event.content)):
                return False
            bodies.append(result_body(event.content))
        return view_payload_covered(*bodies, *views)

    def same_command_result(self, earlier_id: str, call_id: str) -> bool:
        """Equal completed command payloads; callers must also prove validity.

        Transport clocks and descriptions are not command output. No content
        numbers, test timings or output subsets are normalized here.
        """
        from src.engine.detection.redundancy.result_comparison import result_body

        prior = self._visible.get(earlier_id)
        current = self._visible.get(call_id)
        if (prior is None or current is None
                or current.evidence.observation not in {READ_ONLY_COMMAND, CHECK_COMMAND}
                or prior.evidence.observation != current.evidence.observation
                or prior.command_identity != current.command_identity):
            return False
        outputs = []
        for owner, cutoff in [(earlier_id, current.request_at), (call_id, None)]:
            state = self.call_state(owner, cutoff)
            results = self.results_of(owner, cutoff)
            if (state is None or state.status != 'success' or state.execution_ended_at is None
                    or not results or any(event.status != 'success'
                        or event.result_status != 'complete' or not event.content
                        or _TRUNCATION.search(event.content) for _, event in results)):
                return False
            outputs.append([result_body(event.content) for _, event in results])
        return outputs[0] == outputs[1]

    def repeated_check(self, call_id: str) -> dict | None:
        """A completed check repeats the latest valid identical check outcome."""
        from src.engine.semantics.check_results import stable_check_result

        item = self._visible.get(call_id)
        if item is None or item.evidence.observation != CHECK_COMMAND:
            return None
        state = self.call_state(call_id)
        own = self.results_of(call_id)
        if (state is None or state.status != 'success' or state.execution_ended_at is None
                or state.background or not own or any(event.result_status != 'complete'
                or event.status != 'success' or not event.content or _TRUNCATION.search(event.content)
                for _, event in own)):
            return None
        before = item.request_at
        entries = self.valid_observations(call_id, before, check_scope=True)
        entries = [entry for entry in entries if not entry.get('truncated')
                   and (not entry.get('appended_filter')
                        or 'cargo test' in (_command_text(self.adapted[call_id]) or ''))]
        if not entries:
            return None
        prior = entries[-1]['call_id']
        earlier = self.results_of(prior, before)
        if (not earlier or any(event.status != 'success' or event.result_status != 'complete'
                or not event.content or _TRUNCATION.search(event.content) for _, event in earlier)):
            return None
        receipt = self._receipt_only_repeat(call_id, prior, before, own, earlier)
        if receipt is not None:
            return receipt
        left = [stable_check_result(event.content) for _, event in earlier]
        right = [stable_check_result(event.content) for _, event in own]
        command = _command_text(self.adapted[call_id]) or ''
        # This increment is the test outcome condition. Generic checks retain
        # their existing repetition threshold; a bare "ok" is not a test report.
        if not (('cargo test' in command and any('test result:' in text for text in right))
                or ('pytest' in command and any(
                        re.search(r"\b\d+ passed(?:, \d+ \w+)* in <elapsed>", text)
                        for text in right))):
            return None
        covered_tail = ('cargo test' in command and len(left) == len(right) == 1
                        and set(right[0].splitlines()) <= set(left[0].splitlines()))
        if (left != right and not covered_tail) or not all(left):
            return None
        return {'call_id': prior, 'result_events': [event.event_id for _, event in earlier],
                'current_result_events': [event.event_id for _, event in own]}

    def _receipt_only_repeat(
        self, call_id: str, prior: str, before: int,
        own: list, earlier: list,
    ) -> dict | None:
        """A.1 repeat of a terminal call whose result is only the IDE receipt.

        Copilot IDE's ``run_in_terminal`` export keeps ``Status: **completed**``
        with a null ``toolCallResult``; the terminal output is missing, so the
        two results are unknown rather than equal.  When both records are such
        receipts, the command text is identical, the earlier call completed,
        and nothing between them could change the state, the second run asks
        the same check again and adds no observation.
        """
        current = self.adapted.get(call_id)
        previous = self.adapted.get(prior)
        if (current is None or previous is None
                or not _copilot_terminal_receipt_call(current)
                or not _copilot_terminal_receipt_call(previous)):
            return None
        command = _command_text(current)
        if command is None or command != _command_text(previous):
            return None
        prior_state = self.call_state(prior, before)
        if (prior_state is None or prior_state.status != 'success'
                or prior_state.execution_ended_at is None):
            return None
        for events in (earlier, own):
            if not events or any(not _copilot_terminal_receipt(event.content)
                                 for _, event in events):
                return None
        if not self._receipt_quiet_between(prior, call_id, before):
            return None
        return {'call_id': prior, 'receipt_only': True,
                'result_events': [event.event_id for _, event in earlier],
                'current_result_events': [event.event_id for _, event in own]}

    def _receipt_quiet_between(self, prior: str, call_id: str, before: int) -> bool:
        """Nothing between the prior's completion and this request could change
        what the same check observes: no write, no command whose effect is
        unknown, no user message, no compaction."""
        prior_state = self.call_state(prior, before)
        if prior_state is None or prior_state.execution_ended_at is None:
            return False
        start = prior_state.execution_ended_at
        if start >= before:
            return False
        resets = ("full_compaction", "partial_compaction", "user_message",
                  "user_words_in_result", "unbound_user_words_in_result")
        if any(start < item.position < before
               for item in self.run_events.events(resets, before)):
            return False
        states = self.call_states(before)
        for writer in self._file_writers:
            if writer.request_at >= before:
                continue
            if writer.request_at >= start or end_of(states.get(writer.call_id)) > start:
                return False
        for writer in self._unknown_writers:
            if start < writer.request_at < before and writer.call_id not in {prior, call_id}:
                return False
        return True

    def covered_command_observation(self, call_id: str) -> dict | None:
        """A.1-E4: the current non-empty output already sits inside an earlier
        completed observation — a sub-observation of a compound call, or a
        proven projection (appended stage, tighter head/tail bound, or a
        proven read-only script whose earlier ``| head -N`` underflowed).

        Everything between the prior's end and this request must be quiet:
        no user message, reset, write, or unclassified call; the prior may
        not be failed, unfinished, truncated, still-busy, externally active
        on the observed paths, or holding an unreleased lease.
        """
        from src.engine.detection.redundancy.result_comparison import result_body

        item = self._visible.get(call_id)
        adapted = self.adapted.get(call_id)
        if item is None or adapted is None or not adapted.request_complete:
            return None
        command = _command_text(adapted)
        if command is None:
            return None
        if settings.enabled("RQ1_A1_CLOCK_BOUND") and _clock_bound(command):
            return None
        observation = item.evidence.observation
        if observation == CHECK_COMMAND:
            return None
        script_pending = observation != READ_ONLY_COMMAND
        if script_pending and not self._command_script_readonly(
                command, adapted.cwd, item.request_at):
            return None
        before = item.request_at
        state = self.call_state(call_id)
        own = self.results_of(call_id)
        if (state is None or state.status != 'success' or state.background
                or state.execution_ended_at is None or not own):
            return None
        own_body = '\n'.join(result_body(event.content or '') for _, event in own)
        if own_body.strip() in _COMMAND_EMPTY_RECEIPTS:
            return None
        base = pipeline_base_text(command) or command
        keys = (
            ("compound", f"command-seg:{_command_identity_text(command, adapted)}"),
            ("projection", f"command-proj:{_command_identity_text(base, adapted)}"),
        )
        candidates = []
        seen = set()
        for kind, key in keys:
            for access in self.resources.accesses(key, before):
                if access.call_id == call_id or access.call_id in seen:
                    continue
                seen.add(access.call_id)
                candidates.append((access.request_at, access.call_id, kind))
        candidates.sort(reverse=True)
        states = None
        for _at, prior, kind in candidates:
            if states is None:
                states = self.call_states(before)
            proof = self._coverage_proof(
                prior, call_id, kind, command, own_body, own,
                before=before, states=states, script_pending=script_pending)
            if proof is not None:
                return proof
        return None

    def _coverage_proof(
        self, prior: str, call_id: str, kind: str, command: str,
        own_body: str, own: list, *, before: int, states: Mapping[str, CallState],
        script_pending: bool,
    ) -> dict | None:
        from src.engine.detection.redundancy.result_comparison import result_body

        prior_item = self._visible.get(prior)
        prior_adapted = self.adapted.get(prior)
        if prior_item is None or prior_adapted is None:
            return None
        prior_command = _command_text(prior_adapted) or ''
        if not prior_command or prior_command == command:
            return None
        state = states.get(prior)
        if state is None or state.execution_ended_at is None or state.execution_ended_at >= before:
            return None
        prior_results = self.results_of(prior, before)
        if state.background:
            # E4: a background prior counts only once its task/session is
            # joined by identifier and confirmed complete; the joined poll
            # result, not the launch receipt, carries the observed output.
            if state.execution_status != 'success':
                return None
            prior_results = self._joined_background_results(prior, before)
        elif state.status != 'success':
            return None
        if not prior_results or any(event.status != 'success' for _, event in prior_results):
            return None
        prior_end = max(state.execution_ended_at,
                        max(position for position, _ in prior_results))
        prior_raw = '\n'.join(event.content or '' for _, event in prior_results)
        # Session-backed partial output must be re-attached before use.
        if _PROCESS_START_MARK in prior_raw and _PROCESS_END_MARK not in prior_raw:
            return None
        if _TRUNCATION.search(prior_raw) or _COMMAND_PROOF_FAIL.search(prior_raw):
            return None
        prior_body = '\n'.join(result_body(event.content or '') for _, event in prior_results)
        reset_kinds = ['full_compaction', 'user_message', 'user_words_in_result',
                       'unbound_user_words_in_result', 'external_effect_unknown']
        if settings.enabled('RQ1_A3_READONLY_REPEAT'):
            reset_kinds.append('a3_user_words_in_result')
        if any(event.position > prior_item.request_at
               for event in self.run_events.events(reset_kinds, before)):
            return None
        if any(prior in event.call_ids and event.position > prior_item.request_at
               for event in self.run_events.events(('partial_compaction',), before)):
            return None
        if any(prior_end < item.request_at < before and item.call_id not in {prior, call_id}
               for item in (*self._file_writers, *self._unknown_writers)):
            return None
        stripped = own_body.strip()
        if not (stripped in prior_body or all(
                line in prior_body for line in own_body.splitlines() if line.strip())):
            return None
        if kind == 'projection' and not self._projection_proven(
                command, prior_command, prior_body,
                pending_script=script_pending,
                prior_script=self._command_script_readonly(
                    prior_command, prior_adapted.cwd, prior_item.request_at)):
            return None
        busy_text = own_body if kind == 'compound' else prior_body
        if _COMMAND_BODY_BUSY.search(busy_text):
            return None
        if self._external_active_between(prior_end, before, command):
            return None
        if self.outstanding_lease(prior):
            return None
        return {'call_id': prior, 'kind': kind,
                'result_events': [event.event_id for _, event in prior_results],
                'current_result_events': [event.event_id for _, event in own]}

    def _joined_background_results(self, prior: str, before: int) -> list | None:
        """The poll result that joins ``prior``'s background session/task.

        A launched background call records only a receipt; its real output
        arrives on a later poll of the same session/task identifier. The
        last poll proving the task ended is its joined observation.
        """
        from src.engine.modeling.observation.background import (
            poll_shows_end, poll_target, receipt_identity)

        adapted = self.adapted.get(prior)
        if adapted is None:
            return None
        raw = '\n'.join(event.content or ''
                        for _, event in self.results_of(prior, before))
        identity = receipt_identity(raw, adapted.tool_action.tool_name)
        if identity is None:
            return None
        kind, identifier = identity
        claude = {'claude', 'claude_bash', 'claude_agent'}
        joined = []
        for call_id, other in self.adapted.items():
            if call_id == prior:
                continue
            target = poll_target(other.tool_action.tool_name,
                                 other.parameters, other.family)
            if target is None or target[1] != identifier:
                continue
            if target[0] != kind and not (target[0] in claude and kind in claude):
                continue
            for position, event in self.results_of(call_id, before):
                if (event.status == 'success'
                        and poll_shows_end(target[0], event.content or '')):
                    joined.append((position, event))
        return joined[-1:] if joined else None

    def _projection_proven(
        self, command: str, prior_command: str, prior_body: str,
        *, pending_script: bool, prior_script: bool,
    ) -> bool:
        """The current output is provably a projection of the earlier one."""
        if command.startswith(prior_command + ' |') or command.startswith(prior_command + '|'):
            return True
        mine = _COMMAND_PIPE_BOUND.search(command)
        theirs = _COMMAND_PIPE_BOUND.search(prior_command)
        if (mine and theirs and mine[1] == theirs[1]
                and int(mine[2]) <= int(theirs[2])
                and command[:mine.start()].strip() == prior_command[:theirs.start()].strip()):
            return True
        # A proven read-only script whose earlier `| head -N` returned fewer
        # lines than the bound gave the complete output; a projection of the
        # same pipeline base re-shows part of it.
        if pending_script and prior_script:
            head = _COMMAND_PIPE_HEAD.search(prior_command)
            if (head and len(prior_body.splitlines()) < int(head[1])
                    and pipeline_base_text(command) == pipeline_base_text(prior_command)):
                return True
        return False

    def _script_source_map(self) -> dict[str, list[tuple[int, str]]]:
        """``{normalized .py path: [(request position, source)]}`` from recorded writes."""
        if self._script_sources is not None:
            return self._script_sources
        sources: dict[str, list[tuple[int, str]]] = {}
        for owner, adapted in self.adapted.items():
            item = self._visible.get(owner)
            at = item.request_at if item is not None else self._request_at.get(owner, -1)
            if adapted.operation == 'file_write':
                parameters = arguments_dict(adapted.parameters)
                path = next((parameters[key] for key in
                             ('file_path', 'filePath', 'path', 'TargetFile')
                             if isinstance(parameters.get(key), str)), None)
                content = next((parameters[key] for key in ('content', 'CodeContent')
                                if isinstance(parameters.get(key), str)), None)
                if isinstance(path, str) and path.endswith('.py') and isinstance(content, str):
                    sources.setdefault(normalize_path(path, adapted.cwd), []).append((at, content))
            command = _command_text(adapted)
            if command:
                for match in _HEREDOC_WRITE.finditer(command):
                    if match[1].endswith('.py'):
                        sources.setdefault(
                            normalize_path(match[1], adapted.cwd), []).append((at, match[3]))
        for entries in sources.values():
            entries.sort()
        self._script_sources = sources
        return sources

    def _command_script_readonly(self, command: str, cwd: str | None, before: int) -> bool:
        """Every segment runs a fully-shown script proven read-only by its source."""
        from src.engine.semantics.script_readonly import python_script_readonly
        from src.engine.semantics.shell_words import _PIPE_FILTERS, _segments

        segments = _segments(command, sequences=True)
        if not segments:
            return False
        for segment in segments:
            first = segment[0]
            head = first[0].replace('\\', '/').rsplit('/', 1)[-1]
            if head not in {'python', 'python3', 'py'} or len(first) < 2 or not first[1].endswith('.py'):
                return False
            entries = self._script_source_map().get(normalize_path(first[1], cwd), ())
            proven = False
            for at, content in reversed(entries):
                if at < before:
                    proven = python_script_readonly(content)
                    break
            if not proven:
                return False
            for stage in segment[1:]:
                if stage[0] not in _PIPE_FILTERS or not _PIPE_FILTERS[stage[0]](stage[1:]):
                    return False
        return True

    def _external_active_between(self, start: int, before: int, command: str) -> bool:
        """An assistant line names a path this command observes and calls it still worked on."""
        tokens = _COMMAND_PATH_TOKENS.findall(command)
        if not tokens:
            return False
        for position in range(int(start) + 1, int(before)):
            event = self.events[position]
            if event.kind != 'message' or getattr(event, 'role', None) != 'assistant':
                continue
            for line in (event.content or '').splitlines():
                if any(token in line for token in tokens) and _COMMAND_ACTIVE_WORDS.search(line):
                    return True
        return False

    def outstanding_lease(self, call_id: str, before: int | None = None) -> bool:
        """The call's output last records a resource claimed, with no release."""
        from src.engine.detection.redundancy.result_comparison import result_body

        body = '\n'.join(result_body(event.content or '')
                         for _, event in self.results_of(call_id, before))
        states = {}
        for match in _COMMAND_LEASE.finditer(body):
            states[match[1]] = match[2]
        return 'claimed' in states.values()

    def external_worker_between(self, prior_call_id: str, call_id: str) -> bool:
        """An external worker was explicitly launched on the observed object:
        the pending call's working-directory basename appears in an intervening
        call's arguments and an assistant line says the worker is active."""
        adapted = self.adapted.get(call_id)
        if adapted is None:
            return False
        parameters = arguments_dict(adapted.parameters)
        root = next((parameters[key] for key in ('workdir', 'Cwd', 'cwd')
                     if isinstance(parameters.get(key), str)), '')
        objname = root.replace('\\', '/').rstrip('/').rsplit('/', 1)[-1]
        if not objname:
            return False
        before = self._request_at.get(call_id)
        if before is None:
            return False
        prior_results = self.results_of(prior_call_id, before)
        prior_end = max((position for position, _ in prior_results),
                        default=self._request_at.get(prior_call_id) or -1)
        worker_lines = []
        mid_arguments = []
        for position in range(int(prior_end) + 1, int(before)):
            event = self.events[position]
            if event.kind == 'tool_call':
                arguments = getattr(event, 'arguments', None) or getattr(event, 'arguments_raw', None)
                if arguments is not None:
                    mid_arguments.append(json.dumps(arguments, ensure_ascii=False))
            elif event.kind == 'message' and getattr(event, 'role', None) == 'assistant':
                for line in (event.content or '').splitlines():
                    if _WORKER_ACTIVE.search(line) and not _WORKER_NEGATED.search(line):
                        worker_lines.append(line)
        return bool(worker_lines) and objname in '\n'.join(mid_arguments)

    def empty_read_receipt(self, call_id: str, before: int | None = None) -> dict | None:
        """Successful native read request whose exported result has no body.

        This proves request execution only, not file content or an empty file.
        Shells, web queries, polls and missing result events are excluded.
        """
        item = self._visible.get(call_id)
        adapted = self.adapted.get(call_id)
        state = self.call_state(call_id, before)
        results = self.results_of(call_id, before)
        if (item is None or adapted is None or not adapted.request_complete
                or item.evidence.observation not in {FILE_READ, SEARCH}
                or item.operation == 'shell_command'
                or state is None or state.status != 'success' or state.background
                or state.execution_ended_at is None or not results
                or any((event.content or '').strip() for _, event in results)):
            return None
        return {'ranges': {path: list(span) if span is not None else None
                           for path, span in zip(item.paths, item.ranges)},
                'signature': item.signature, 'observation': item.evidence.observation,
                'result_events': [event.event_id for _, event in results],
                'observed_at': max(position for position, _ in results)}

    def read_extents(self, call_id: str, before: int | None = None) -> dict[str, dict]:
        """Native single-file read receipts with visible-result provenance.

        A whole-file marker applies to one file, never to every file in a
        multi-command result. This supplements existing validity indexes;
        it does not infer that an earlier observation is still valid.
        """
        import hashlib
        from src.engine.semantics.read_coverage import read_extent, numbered_shell_output
        from src.engine.detection.redundancy.result_comparison import result_body

        item = self._visible.get(call_id)
        state = self.call_state(call_id, before)
        results = self.results_of(call_id, before)
        if (item is None or item.evidence.observation != FILE_READ
                or len(item.paths) != 1 or len(item.ranges) != 1
                or state is None or state.status != 'success' or state.background
                or state.execution_ended_at is None or not results):
            return {}
        position, event = results[-1]
        extent = read_extent(item.ranges[0], event.content,
                             complete=event.result_status == 'complete')
        numbered = (numbered_shell_output(_command_text(self.adapted[call_id]), result_body(event.content or ''))
                    if event.result_status == 'complete' and len(results) == 1 else None)
        if numbered:
            extent.update(range=[1, max(numbered)], total_lines=max(numbered), whole_file=True,
                          alignment_fragment=False)
        if extent['range'] is None:
            return {}
        extent.update(observed_at=position, result_events=[event.event_id],
                      content_version=hashlib.sha256((event.content or '').encode()).hexdigest())
        return {item.paths[0]: extent}

    def results_of(self, call_id: str, before: int | None = None) -> list[tuple[int, Any]]:
        cutoff = math.inf if before is None else before
        return [(position, event) for position, event in self._results.get(call_id, ())
                if position < cutoff]

    def _reported_write_paths(self, call_id: str, before: int) -> frozenset[str]:
        """11-18: files a command's own output says it rewrote ("formatted src/a.rs").

        The output counts up to *before*: the call's results plus, for a command
        left running in a shell session, what the agent's later polls of that
        session (``write_stdin`` with its session id) returned.  The record then
        shows the command wrote those files, as a redirect in its text would.
        """
        polls = getattr(self, "_session_polls", None)
        if polls is None:
            polls = {}
            for cid, adapted in self.adapted.items():
                if (adapted.tool_action.tool_name or "") not in _SESSION_POLL_TOOLS:
                    continue
                session = _mapping(adapted.parameters).get("session_id")
                if session is not None:
                    polls.setdefault(str(session), []).append(cid)
            self._session_polls = polls
        texts = [event.content or "" for _, event in self.results_of(call_id, before)]
        sessions = {match.group(1) for text in texts for match in _SESSION_STARTED.finditer(text)}
        for session in sessions:
            for poll in polls.get(session, ()):
                texts.extend(event.content or "" for _, event in self.results_of(poll, before))
        cwd = self.adapted[call_id].cwd
        return frozenset(normalize_path(match.group("path"), cwd)
                         for text in texts for match in _REPORTED_FORMAT.finditer(text))

    def call_state(self, call_id: str, before: int | None = None) -> CallState | None:
        return self._state(call_id, before)

    def call_states(self, before: int | None = None) -> dict[str, CallState]:
        states = {}
        for call_id in dict.fromkeys((*self._results, *self._completions)):
            state = self._state(call_id, before)
            if state is not None:
                states[call_id] = state
        return states

    def _state(self, call_id: str, before: int | None) -> CallState | None:
        cutoff = math.inf if before is None else before
        history = [(position, event) for position, event in self._results.get(call_id, ())
                   if position < cutoff]
        if not history:
            completion = self._completions.get(call_id)
            if completion is not None and completion[0] < cutoff:
                return completion_call_state(*completion)
            return None
        ending = self._endings.get(call_id)
        ended_at = None
        execution_status = None
        if ending is not None and ending[0] < cutoff:
            ended_at, execution_status = ending
        return _synthesize_call_state(
            history,
            background_end=ended_at,
            tool_name=self._tool_names.get(call_id, ""),
            forced_background=call_id in self._forced_background,
            execution_status=execution_status,
        )

    def outcome(self, call_id: str, before: int | None = None) -> str | None:
        results = self.results_of(call_id, before)
        if not results:
            return "unknown_end"
        return result_outcome(results[-1][1])

    def valid(self, call_id: str, before: int | None = None) -> str:
        """§6: whether one observation still reflects its resource at *before*."""
        if self.outcome(call_id, before) != "ok":
            return "unknown"
        start = self._request_at.get(call_id)
        if start is None:
            return "unknown"
        cutoff = math.inf if before is None else before
        paths = [
            access.resource_key.removeprefix("file:")
            for access in self.resources.of_call(call_id)
            if access.kind in {"read", "search", "fetch"}
            and access.resource_key.startswith("file:")
        ]
        writes = [access for access in self.resources.writes(before)
                  if access.request_at < cutoff]
        for access in writes:
            if access.write_effect not in {"structured_write", "named_write"}:
                continue
            if not self._barrier_after(access.call_id, before, start):
                continue
            written = access.resource_key.removeprefix("file:")
            if written and any(may_be_same_file(written, path) for path in paths):
                return "false"
        for access in writes:
            if access.write_effect not in {
                    "broad_write", "unrecognized", "external_action", "process_control"}:
                continue
            if self._barrier_after(access.call_id, before, start):
                return "unknown"
        if any(state.background and state.execution_ended_at is None
               for state in self.call_states(before).values()):
            return "unknown"
        if any(event.position > start for event in self.run_events.events(
                kinds=("user_message", "user_words_in_result", "full_compaction", "external_effect_unknown"),
                before=before)):
            return "unknown"
        contents = [(position, event) for position, event in self.results_of(call_id, before)
                    if event.content]
        if not contents:
            return "unknown"
        content = contents[-1][1]
        if content.result_status != "complete" or _TRUNCATION.search(content.content or ""):
            return "unknown"
        return "true"

    def _barrier_after(self, call_id: str, before: int | None, start: int) -> bool:
        """A write barrier that ends after *start* and was not refused or cancelled."""
        if end_of(self._state(call_id, before)) <= start:
            return False
        return self.outcome(call_id, before) not in {"rejected", "interrupted"}

    def visible(
        self, call_id: str, agent_run: str, before: int | None = None,
        request_event: Any | None = None,
    ) -> tuple[bool, str]:
        """§7: whether the last result of *call_id* is visible in *agent_run*."""
        results = self.results_of(call_id, before)
        if not results:
            return False, "order"
        result_at, result = results[-1]
        evidence = self._evidence(result, request_event)
        if self._call_runs.get(call_id, "main") != agent_run:
            return False, evidence
        if request_event is not None and self._same_reply(call_id, result, request_event):
            return False, evidence
        for item in self.run_events.events(
                kinds=("full_compaction", "partial_compaction"),
                before=before, agent_run=agent_run):
            if item.position <= result_at:
                continue
            if item.kind == "full_compaction" or call_id in item.call_ids:
                return False, evidence
        return True, evidence

    def _same_reply(self, call_id: str, result: Any, request_event: Any) -> bool:
        """Whether the result and the current request came from the same reply."""
        call_event = self._call_events.get(call_id, result)
        first = getattr(call_event, "reply", None)
        second = getattr(request_event, "reply", None)
        if first is not None and second is not None:
            return first == second
        first = getattr(call_event, "batch_id", None)
        second = getattr(request_event, "batch_id", None)
        return first is not None and first == second

    def _evidence(self, result: Any, request_event: Any) -> str:
        """``key`` when the current request names this result, else ``order``.

        ``request_result_ids`` arrives with s2d; until then no request carries
        it and every visibility answer stays at ``order``.
        """
        ids = (getattr(request_event, "request_result_ids", None)
               if request_event is not None else None)
        if not ids:
            return "order"
        names = {
            getattr(result, name, None)
            for name in ("event_id", "call_id", "original_call_id")
        } - {None}
        return "key" if names & set(ids) else "order"

    def task_of(self, call_id: str) -> str | None:
        adapted = self.adapted.get(call_id)
        if adapted is None or adapted.operation != "subagent":
            return None
        parameters = arguments_dict(adapted.parameters)
        for key in ("prompt", "description", "task", "message"):
            value = parameters.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None

    def report_of(self, call_id: str, before: int | None = None) -> str | None:
        adapted = self.adapted.get(call_id)
        if adapted is None or adapted.operation != "subagent":
            return None
        results = self.results_of(call_id, before)
        return results[-1][1].content if results else None
