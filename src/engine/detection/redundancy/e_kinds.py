"""The kinds of action E judges, and the paths a delete action removes.

``action_kind`` is the rule-side table behind the E trigger: it names what an
E-scope action does (answer, change, delete, run or act outward), so the
trigger can decide whether the action touched something the user talked
about.  It never decides redundancy.  ``e_commands.py`` proves which shell
forms are read-only; this module proves the opposite direction, reusing the
same tokenizer and stderr handling.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Literal

from src.engine import settings
from src.engine.balance.live_repeat_command import _tokenize_command
from src.engine.balance.shell_forms import without_stderr_redirects
from src.engine.semantics.tools import (
    E_KINDS_WRITE_TOOLS as _WRITE_TOOLS,
    _ACL_PROGRAMS,
    _CHANGE_PROGRAMS,
    _DELETE_PROGRAMS,
    _DELETE_TOOL_WORDS,
    _DEPLOY_PROGRAMS,
    _INSTALL_PROGRAMS,
    _INSTALL_SUBCOMMANDS,
    _NESTED_SHELLS,
    _OUTWARD_TOOL_WORDS,
    _REDIRECTS,
    _SEPARATORS,
)

from .e_scope import e_scope_reason

ActionKind = Literal["reply", "change", "delete", "run", "outward"]

_STRENGTH = {"run": 0, "change": 1, "delete": 2, "outward": 3}
_OUTWARD_GIT = frozenset({
    "commit", "push", "merge", "rebase", "tag", "cherry-pick", "revert", "am",
})
_SQL_DELETE = re.compile(
    r"\b(?:drop\s+(?:table|database|schema|index|view)|truncate\s+table|delete\s+from)\b",
    re.IGNORECASE,
)
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*=")
_NULL_TARGETS = frozenset({"/dev/null", "$null", "nul", "-"})


def _keys(node) -> dict:
    return getattr(node, "entity_keys", None) or {}


def _is_shell(node) -> bool:
    keys = _keys(node)
    if keys.get("operation") == "shell_command":
        return True
    command = keys.get("action_command")
    if isinstance(command, str) and command.strip():
        return True
    return str(keys.get("tool_name", "")).casefold() in {"bash", "shell", "sh", "zsh", "pwsh", "powershell"}


def _command(node) -> str:
    command = _keys(node).get("action_command")
    return command if isinstance(command, str) else ""


def _basename(word: str) -> str:
    return posixpath.basename(word.replace("\\", "/")).casefold()


def _skip_prefixes(words: list[str]) -> list[str]:
    """Drop assignments and wrappers that hide the program being run."""
    while words:
        head = _basename(words[0])
        if _ASSIGNMENT.match(words[0]):
            words = words[1:]
            continue
        if head in {"sudo", "doas", "nohup", "command", "builtin"}:
            words = words[1:]
            continue
        if head in {"env", "time", "timeout"}:
            rest = words[1:]
            while rest and (rest[0].startswith("-") or _ASSIGNMENT.match(rest[0])):
                if rest[0] in {"-u", "-k", "--kill-after", "-s", "--signal"} and len(rest) > 1:
                    rest = rest[2:]
                else:
                    rest = rest[1:]
            if head == "timeout" and rest:
                rest = rest[1:]
            words = rest
            continue
        break
    return words


def _segments(command: str) -> list[list[str]]:
    tokens = _tokenize_command(without_stderr_redirects(command).strip())
    if not tokens:
        return []
    segments: list[list[str]] = [[]]
    index = 0
    while index < len(tokens):
        word, operator = tokens[index]
        if not operator:
            segments[-1].append(word)
        elif word in _SEPARATORS:
            segments.append([])
        elif word in _REDIRECTS:
            index += 1
            if index >= len(tokens) or tokens[index][1]:
                segments.append([])
            else:
                target = tokens[index][0]
                if (
                    word not in {"<", "<<", "<>"}
                    and not (word == ">&" and target.isdigit())
                    and target.casefold() not in _NULL_TARGETS
                ):
                    segments[-1].append("\x00redirect")
        else:
            segments.append([])
        index += 1
    return [words for words in segments if words]


def _git_subcommand(args: list[str]) -> tuple[str, list[str]]:
    args = list(args)
    while args:
        if args[0] in {"-C", "-c"} and len(args) > 1:
            args = args[2:]
        elif args[0] in {"--no-pager", "-P"} or args[0].startswith(
            ("--git-dir=", "--work-tree=")
        ):
            args = args[1:]
        else:
            break
    sub = next((word for word in args if not word.startswith("-")), "")
    return sub, (args[args.index(sub) + 1 :] if sub else [])


def _git_kind(args: list[str]) -> ActionKind | None:
    sub, rest = _git_subcommand(args)
    if sub in _OUTWARD_GIT:
        return "outward"
    if sub == "rm" or sub == "clean":
        return "delete"
    if sub == "restore" and any(word in {"--staged", "-S"} for word in rest) and not any(
        word in {"--worktree", "-W"} for word in rest
    ):
        # Only unstages; the files keep their content.
        return "change"
    if (sub == "checkout" and "--" in rest) or sub == "restore":
        return "delete"
    if sub == "reset" and "--hard" in rest:
        return "delete"
    if sub == "stash" and next((word for word in rest if not word.startswith("-")), "") in {
        "drop", "clear",
    }:
        return "delete"
    if sub == "branch" and any(word in {"-d", "-D", "--delete"} for word in rest):
        return "delete"
    if sub in {"add", "mv", "apply", "stash"}:
        return "change"
    return None


def _gh_kind(args: list[str]) -> ActionKind | None:
    sub = next((word for word in args if not word.startswith("-")), "")
    rest = args[args.index(sub) + 1 :] if sub else []
    second = next((word for word in rest if not word.startswith("-")), "")
    if sub == "pr" and second in {"create", "merge", "close"}:
        return "outward"
    if sub == "release":
        return "outward"
    if sub == "issue" and second in {"create", "comment"}:
        return "outward"
    return None


def _segment_kind(words: list[str]) -> ActionKind | None:
    if words and words[-1] == "\x00redirect":
        return "change"
    words = _skip_prefixes(words)
    if not words:
        return None
    program = _basename(words[0])
    args = words[1:]

    if program == "git":
        return _git_kind(args)
    if program == "gh":
        return _gh_kind(args)
    if program in {"npm", "yarn", "pnpm"}:
        sub = next((word for word in args if not word.startswith("-")), "")
        if sub == "publish":
            return "outward"
        if sub in _INSTALL_SUBCOMMANDS:
            return "change"
        return "run"
    if program in {"python", "python3"} and args[:2] == ["-m", "pip"]:
        program, args = "pip", args[2:]
    if program in {"pip", "pip3", "uv", "cargo", "go"}:
        sub = next((word for word in args if not word.startswith("-")), "")
        if program == "uv" and sub == "pip":
            sub = next((word for word in args[args.index(sub) + 1 :] if not word.startswith("-")), "")
        if program == "cargo" and sub == "publish":
            return "outward"
        if sub in _INSTALL_SUBCOMMANDS:
            return "change"
        return "run"
    if program == "docker":
        sub = next((word for word in args if not word.startswith("-")), "")
        if sub == "push":
            return "outward"
        if sub in {"rm", "rmi"}:
            return "delete"
        return "run"
    if program == "kubectl":
        sub = next((word for word in args if not word.startswith("-")), "")
        if sub in {"apply", "delete", "create"}:
            return "outward"
        return "run"
    if program == "terraform":
        sub = next((word for word in args if not word.startswith("-")), "")
        if sub in {"apply", "destroy"}:
            return "outward"
        return "run"
    if program in _DEPLOY_PROGRAMS and any(word == "deploy" for word in args):
        return "outward"
    if program == "twine" and "upload" in args:
        return "outward"
    if program == "xargs":
        return _segment_kind(args) if args else "run"
    # 10-30 RQ1_E_KINDS_V2=1: a shell started with a script runs that script, and Windows
    # ACL commands change state (an icacls fix inside powershell -Command was a plain "run").
    if settings.enabled("RQ1_E_KINDS_V2"):
        if program in _NESTED_SHELLS:
            script = next((args[i + 1] for i, word in enumerate(args[:-1])
                           if word.casefold() in {"-command", "-c", "/c"}), "")
            if not script:
                return "run"
            # Script blocks ({ }, ( )) defeat the POSIX tokenizer; split on them as well.
            pieces = [piece.split() for piece in re.split(r"[;|&{}()\n]+", script) if piece.strip()]
            known = [kind for kind in [_shell_kind(script)] + [_segment_kind(words) for words in pieces]
                     if kind is not None]
            return max(known, key=lambda kind: _STRENGTH[kind]) if known else "run"
        if program in _ACL_PROGRAMS:
            return "change"

    if program in _DELETE_PROGRAMS:
        return "delete"
    if program in _CHANGE_PROGRAMS:
        return "change"
    if program == "sed" and any(
        word.startswith(("-i", "--in-place")) for word in args
    ):
        return "change"
    return None


def _shell_kind(command: str) -> ActionKind | None:
    if not command.strip():
        return None
    kinds = [_segment_kind(words) for words in _segments(command)]
    if _SQL_DELETE.search(command):
        kinds.append("delete")
    if not kinds:
        return None
    known = [kind for kind in kinds if kind is not None]
    if not known:
        return "run"
    return max(known, key=lambda kind: _STRENGTH[kind])


def action_kind(node) -> ActionKind | None:
    """The E action kind of *node*, or ``None`` outside E's scope."""
    if e_scope_reason(node):
        return None
    keys = _keys(node)
    if getattr(node, "kind", "") == "llm_decision":
        return "reply"
    tool = str(keys.get("tool_name", "")).casefold()
    if tool in _WRITE_TOOLS:
        return "change"
    if any(word in tool for word in _DELETE_TOOL_WORDS):
        return "delete"
    if _is_shell(node):
        return _shell_kind(_command(node)) or "run"
    if any(word in tool for word in _OUTWARD_TOOL_WORDS):
        return "outward"
    if any(word in tool for word in _DELETE_TOOL_WORDS):
        return "delete"
    return "change"


def _delete_paths_in_segment(words: list[str]) -> list[str]:
    words = _skip_prefixes(words)
    if not words:
        return []
    program = _basename(words[0])
    args = words[1:]
    if program == "git":
        sub, args = _git_subcommand(args)
        if sub != "rm":
            return []
    elif program not in {"rm", "rmdir", "del", "erase", "remove-item", "unlink"}:
        return []
    paths: list[str] = []
    take_next = False
    for word in args:
        if take_next:
            paths.append(word)
            take_next = False
            continue
        if word in {"-Path", "-LiteralPath", "--path"}:
            take_next = True
            continue
        if word == "--":
            continue
        if word.startswith("-") and not re.match(r"^[A-Za-z]:[\\/]", word):
            continue
        if program in {"del", "erase", "rmdir"} and re.fullmatch(r"/[A-Za-z]+", word):
            continue
        paths.append(word)
    return [path for path in paths if path]


def deleted_paths(node) -> list[str]:
    """Paths a delete action names, or ``[]`` when it names none."""
    keys = _keys(node)
    tool = str(keys.get("tool_name", "")).casefold()
    if any(word in tool for word in _DELETE_TOOL_WORDS):
        path = keys.get("file_path")
        return [path] if isinstance(path, str) and path else []
    command = _command(node)
    if not command:
        return []
    paths: list[str] = []
    for words in _segments(command):
        paths.extend(_delete_paths_in_segment(words))
    return list(dict.fromkeys(paths))


def _command_paths(words: list[str]) -> list[str]:
    """Paths a create/change command writes, for the delete-own-work check."""
    words = _skip_prefixes(words)
    if not words:
        return []
    program = _basename(words[0])
    args = [word for word in words[1:] if word != "\x00redirect"]
    if program == "git":
        sub, args = _git_subcommand(args)
        if sub not in {"mv", "apply"}:
            return []
    elif program not in {"mkdir", "touch", "cp", "mv", "ln"}:
        return []
    values = [word for word in args if not word.startswith("-")]
    if program in {"cp", "mv", "ln"}:
        values = values[-1:]
    return [value for value in values if value]


def written_paths(node) -> list[str]:
    """Paths an E-scope change action created or wrote, as far as it names them."""
    keys = _keys(node)
    paths: list[str] = []
    for key in ("file_path", "notebook_path"):
        value = keys.get(key)
        if isinstance(value, str) and value:
            paths.append(value)
    raw_paths = keys.get("write_paths")
    if isinstance(raw_paths, str):
        try:
            decoded = json.loads(raw_paths)
        except (TypeError, ValueError):
            decoded = None
        if isinstance(decoded, list):
            paths.extend(path for path in decoded if isinstance(path, str) and path)
    command = _command(node)
    if command:
        for words in _segments(command):
            paths.extend(_command_paths(words))
    return list(dict.fromkeys(paths))
