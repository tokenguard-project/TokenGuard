"""Which commands have an irreversible side effect.

This file answers the live adapter's side-effect question by naming the command
heads and subcommands that write.  It is a list of known writes, not a proof
that an unlisted command is read-only.
"""

import re

_DEFAULT_READ_ONLY_HEADS = frozenset(
    {
        "ls",
        "dir",
        "cat",
        "head",
        "tail",
        "grep",
        "rg",
        "find",
        "wc",
        "stat",
        "file",
        "du",
        "df",
        "pwd",
        "printf",
        "echo",
        "which",
        "type",
        "env",
        "sort",
        "uniq",
        "cut",
        "od",
        "xxd",
        "hexdump",
        "strings",
        "diff",
        "jq",
        "basename",
        "dirname",
        "realpath",
        "readlink",
    }
)

_FIND_MUTATING_FLAGS = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fls"}
)


def find_has_mutating_flag(words: list[str] | tuple[str, ...]) -> bool:
    """True when a ``find`` invocation carries a mutating or exec action flag."""

    for arg in words[1:]:
        low = arg.casefold()
        if low in _FIND_MUTATING_FLAGS or low.startswith("-fprint"):
            return True
    return False


def sort_has_output_flag(words: list[str] | tuple[str, ...]) -> bool:
    """True when a ``sort`` invocation writes to a file via ``-o``/``--output``."""

    for arg in words[1:]:
        if arg == "--":
            break
        if arg in {"-o", "--output"} or arg.startswith("--output="):
            return True
        if arg.startswith("-") and not arg.startswith("--") and "o" in arg[1:]:
            return True
    return False


_WRITE_HEADS = frozenset(
    {
        "rm",
        "mv",
        "cp",
        "mkdir",
        "rmdir",
        "touch",
        "tee",
        "chmod",
        "chown",
        "ln",
        "truncate",
        "dd",
        "install",
    }
)

_GIT_WRITE_SUBCOMMANDS = frozenset(
    {
        "add",
        "commit",
        "checkout",
        "reset",
        "merge",
        "rebase",
        "push",
        "clean",
        "stash",
        "apply",
    }
)

_GIT_READ_ONLY_SUBCOMMANDS = frozenset(
    {
        "cat-file",
        "describe",
        "diff",
        "grep",
        "help",
        "log",
        "ls-files",
        "ls-tree",
        "rev-parse",
        "show",
        "shortlog",
        "status",
        "version",
        "whatchanged",
    }
)

_PACKAGE_WRITE_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "npm": frozenset(
        {
            "add",
            "build",
            "ci",
            "dedupe",
            "i",
            "init",
            "install",
            "link",
            "pack",
            "prune",
            "publish",
            "remove",
            "unlink",
            "uninstall",
            "update",
            "upgrade",
        }
    ),
    "pip": frozenset({"build", "download", "install", "uninstall", "wheel"}),
    "pip3": frozenset({"build", "download", "install", "uninstall", "wheel"}),
    "yarn": frozenset(
        {
            "add",
            "build",
            "init",
            "install",
            "link",
            "pack",
            "publish",
            "remove",
            "unlink",
            "up",
            "upgrade",
        }
    ),
    "pnpm": frozenset(
        {
            "add",
            "build",
            "init",
            "install",
            "link",
            "pack",
            "publish",
            "remove",
            "unlink",
            "update",
            "upgrade",
        }
    ),
    "cargo": frozenset(
        {
            "add",
            "build",
            "clean",
            "generate-lockfile",
            "init",
            "install",
            "new",
            "publish",
            "remove",
            "update",
            "vendor",
        }
    ),
    "go": frozenset({"build", "generate", "get", "install"}),
}

_GO_MOD_WRITE_SUBCOMMANDS = frozenset({"download", "edit", "tidy", "vendor"})

_COMMAND_SEPARATORS = frozenset({"|", "||", ";", "&&", "&", "\n"})
_REDIRECTION_OPERATORS = frozenset(
    {">", ">>", "&>", "&>>", ">&", "<", "<<", "<&", "<>", ">|"}
)
_WRITE_REDIRECTION_OPERATORS = frozenset({">", ">>", "&>", "&>>", "<>", ">|"})


def command_write_directories(command: str | None) -> tuple[str, ...]:
    """Relative directory scopes explicitly modified by known setup commands."""
    from src.engine.semantics.shell_words import _segments

    if not isinstance(command, str):
        return ()
    segments = _segments(command.replace("\\", "/"))
    if segments is None or len(segments) != 1 or len(segments[0]) != 1:
        return ()
    words = segments[0][0]
    if (len(words) >= 2 and words[0].rsplit("/", 1)[-1].casefold() in {"entire", "entire.exe"}
            and words[1] == "enable"):
        return (".git/hooks",)
    return ()


_GIT_FETCH_PULL = re.compile(r"(?:^|[;&|]\s*)git\s+(fetch|pull)\b([^;&|\n]*)",
                             re.IGNORECASE)


def git_operation_facts(command: str | None) -> dict[str, str]:
    """Actual subcommand, remote and refspec of a git fetch/pull (G19).

    ``fetch`` updates remote-tracking refs; ``pull`` additionally integrates
    into the current branch.  An option, variable or conditional that makes
    the target unprovable keeps ``git_scope=unknown``.
    """
    if not isinstance(command, str) or not command.strip():
        return {}
    match = _GIT_FETCH_PULL.search(command)
    if match is None:
        return {}
    subcommand = match.group(1).casefold()
    words = [word.strip("'\"") for word in match.group(2).split() if word.strip()]
    positional = [word for word in words if not word.startswith("-")]
    facts = {
        "git_subcommand": subcommand,
        "git_scope": "refs" if subcommand == "fetch" else "worktree",
    }
    if positional:
        facts["git_remote"] = positional[0]
    if len(positional) > 1:
        facts["git_refspec"] = ",".join(positional[1:])
    if any("$" in word or "`" in word for word in words):
        facts["git_scope"] = "unknown"
    return facts


_NULL_WRITE_TARGETS = frozenset({    "/dev/null", "nul", "/dev/stdout", "/dev/stderr", "&1", "&2", "-",
})
_REDIRECT_APPEND = frozenset({">>", "&>>"})
_REDIRECT_REPLACE = frozenset({">", "&>", ">|", "<>"})
_PLAIN_REDIRECT_HEADS = frozenset({"echo", "printf", "cat"})
_PS_CONTENT_HEADS = frozenset({"set-content", "add-content", "out-file"})


def _clean_target(value: str) -> str | None:
    target = str(value or "").strip().strip("'\"")
    if not target or target.casefold() in _NULL_WRITE_TARGETS:
        return None
    if target.startswith("&") or "$" in target or "%" in target:
        return None
    return target


def _sed_in_place_targets(words: list[str]) -> list[str]:
    """File operands of a sed stage that has -i/-iSUFFIX/--in-place."""
    options: list[str] = []
    operands: list[str] = []
    in_place = False
    has_expression = False
    index = 1
    while index < len(words):
        word = words[index]
        if word in {"-e", "--expression"} and index + 1 < len(words):
            has_expression = True
            index += 2
            continue
        if word in {"-f", "--file"} and index + 1 < len(words):
            has_expression = True
            index += 2
            continue
        if word.startswith("--in-place"):
            in_place = True
            index += 1
            continue
        if word.startswith("-") and word != "-":
            if word.startswith("-i") or (word.startswith("-") and "i" in word[1:]
                                         and not word.startswith("--")):
                # -i, -i.bak, -ni, -Ei all request an in-place edit.
                if word.startswith("-i") or "i" in word[1:]:
                    in_place = True
            options.append(word)
            index += 1
            continue
        operands.append(word)
        index += 1
    if not in_place:
        return []
    operands = [word for word in operands if word]
    if not has_expression and operands:
        operands = operands[1:]  # the sed script itself
    return [target for target in (_clean_target(word) for word in operands) if target]


def command_write_facts(command: str | None) -> tuple[dict[str, str], ...]:
    """Literal file writes and their append/replace mode (G07/G08).

    Only the documented forms are returned: ``sed -i``, plain
    ``echo/printf/cat >``/``>>``, and PowerShell ``Set-Content`` /
    ``Add-Content`` / ``Out-File`` including a closed here-string pipeline.
    Redirects of a process's stdout, quoted operators, devices and variable
    targets stay unknown.
    """
    from src.engine.semantics.shell_words import _tokenize_command

    if not isinstance(command, str) or not command.strip():
        return ()
    tokens = _tokenize_command(command.strip())
    if not tokens:
        # Command substitution inside an unquoted word can make the tokenizer
        # give up; a plain echo/printf/cat redirect is still literal outside
        # quotes (G08).  Quoted spans are removed first so a ``>`` in prose or
        # in an argument is never a write.
        skeleton = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', ' ', command)
        found_fallback: list[dict[str, str]] = []
        for match in re.finditer(
                r"\b(echo|printf|cat)\b[^\n;|]*?(>>|>|&>>|&>)\s*([^\s;|&]+)",
                skeleton, re.IGNORECASE):
            target = _clean_target(match.group(3))
            if target:
                found_fallback.append({
                    "path": target,
                    "mode": "append" if ">>" in match.group(2) else "replace",
                    "form": "redirect",
                })
        return tuple(found_fallback)
    found: list[dict[str, str]] = []
    stage_words: list[str] = []
    pending_redirect: str | None = None
    stages: list[tuple[list[str], list[tuple[str, str]]]] = []
    redirects: list[tuple[str, str]] = []
    for value, operator in tokens:
        if pending_redirect is not None:
            if operator:
                pending_redirect = None
                continue
            target = _clean_target(value)
            if target:
                redirects.append((target, "append" if pending_redirect in _REDIRECT_APPEND
                                  else "replace"))
            pending_redirect = None
            continue
        if not operator:
            stage_words.append(value)
            continue
        if value in _REDIRECT_APPEND or value in _REDIRECT_REPLACE:
            pending_redirect = value
            continue
        if value in {"<", "<&", "<<"}:
            pending_redirect = value
            continue
        if value in {"&&", "||", ";", "\n", "|"}:
            stages.append((stage_words, redirects))
            stage_words = []
            redirects = []
            continue
        # An unknown operator makes the whole command unproven.
        return tuple(found)
    if stage_words or redirects:
        stages.append((stage_words, redirects))

    for words, stage_redirects in stages:
        if not words:
            continue
        head = words[0].replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".exe").casefold()
        if head == "sed":
            for target in _sed_in_place_targets(words):
                found.append({"path": target, "mode": "replace", "form": "sed_in_place"})
        if head in _PLAIN_REDIRECT_HEADS:
            for target, mode in stage_redirects:
                found.append({"path": target, "mode": mode, "form": "redirect"})
        if head in _PS_CONTENT_HEADS:
            target = None
            index = 1
            while index < len(words):
                word = words[index]
                if word.casefold() in {"-path", "-filepath", "-literalpath"} \
                        and index + 1 < len(words):
                    target = _clean_target(words[index + 1])
                    break
                index += 1
            if target is None:
                candidates = [word for word in words[1:] if not word.startswith("-")]
                target = next((_clean_target(word) for word in candidates
                               if _clean_target(word) and re.search(r"[./\\]", word)), None)
            if target:
                found.append({
                    "path": target,
                    "mode": "append" if head == "add-content" else "replace",
                    "form": "powershell_content",
                })
        elif head == "tee":
            for word in words[1:]:
                if word.startswith("-"):
                    continue
                target = _clean_target(word)
                if target:
                    found.append({"path": target, "mode": "replace", "form": "tee"})
                break

    # A closed here-string piped into Set-Content/Add-Content/Out-File is a
    # write even when the tokenizer cannot split the literal body.
    here = re.search(
        r"@['\"][\s\S]*?\n['\"]@\s*\|\s*(set-content|add-content|out-file)\b([^\r\n|;]*)",
        command, re.IGNORECASE,
    )
    if here:
        head = here.group(1).casefold()
        tail = here.group(2)
        match = re.search(
            r"(?:-path|-filepath|-literalpath)\s+['\"]?([^'\"\s]+)", tail, re.IGNORECASE)
        target = _clean_target(match.group(1)) if match else None
        if target is None:
            for word in tail.split():
                if word.startswith("-"):
                    continue
                target = _clean_target(word)
                if target:
                    break
        if target:
            found.append({
                "path": target,
                "mode": "append" if head == "add-content" else "replace",
                "form": "herestring_content",
            })

    unique: list[dict[str, str]] = []
    by_target: dict[tuple[str, str], dict[str, str]] = {}
    for item in found:
        key = (item["path"], item["mode"])
        existing = by_target.get(key)
        if existing is None:
            by_target[key] = dict(item)
            unique.append(by_target[key])
        elif item["form"] not in existing["form"].split(","):
            existing["form"] += "," + item["form"]
    return tuple(unique)
