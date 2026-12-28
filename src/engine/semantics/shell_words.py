"""The shared lexical layer of shell semantics.

This file answers how a command line is tokenized and which command forms are
proven read-only or a test/check.  shell.py (reusable reads) and
shell_scope.py (E scope) share it so the three question modules stay separate.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import functools
import re
import posixpath
from collections.abc import Callable, Iterator
from typing import Literal

from src.engine import settings


_ShellToken = tuple[str, bool]

# One online pre/post step may parse the same exact command text many times.
# A scope owns two bounded wrappers over the pure parsers; nothing is shared
# between steps, sessions or the offline path.  Oversized inputs and non-exact
# ``str`` values bypass the cache, so its memory stays bounded by entries and
# by input length.
_PARSE_CACHE_MAX_ENTRIES = 256
_PARSE_CACHE_MAX_CHARS = 4096
_ParseCache = tuple[
    Callable[[str], tuple[_ShellToken, ...] | None],
    Callable[[str], str],
]
_PARSE_CACHE: contextvars.ContextVar[_ParseCache | None] = contextvars.ContextVar(
    "shell_words_parse_cache", default=None
)

_APPLY_PATCH_HEREDOC = re.compile(
    r"apply_patch\s+<<-?\s*['\"]?([A-Za-z_]\w*)['\"]?[ \t]*\r?\n")


_ENV_VALUE_OPTIONS = {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"}


def _env_prefix(text: str) -> bool:
    """A pure ``env`` launcher wrapper: options and NAME=value pairs only."""
    words = text.split()
    if not words or words[0] != "env":
        return False
    index = 1
    while index < len(words):
        word = words[index]
        if word in _ENV_VALUE_OPTIONS:
            index += 2
        elif word.startswith("-") and len(word) > 1 \
                or re.fullmatch(r"[A-Za-z_]\w*=\S*", word):
            index += 1
        else:
            return False
    return index >= len(words)


def _shell_apply_patch(command: str | None) -> str | None:
    """The patch body when a command is one ``apply_patch <<'DELIM'`` heredoc.

    Any text before the call other than a pure ``env`` launcher, or any line
    after the closing delimiter, keeps the command an ordinary shell call:
    only a lone patch invocation adapts.
    """
    if not isinstance(command, str):
        return None
    match = _APPLY_PATCH_HEREDOC.search(command)
    if match is None:
        return None
    prefix = command[:match.start()].strip()
    if prefix and not _env_prefix(prefix):
        return None
    lines = command[match.end():].splitlines()
    for index in range(len(lines) - 1, -1, -1):
        line = lines[index].strip()
        if not line:
            continue
        if line == match.group(1):
            return "\n".join(lines[:index])
        if line == "*** End Patch":
            # Unterminated heredoc (the delimiter never arrived): the body
            # still ends at ``*** End Patch`` with nothing after it.
            return "\n".join(lines[:index + 1])
        return None
    return None


def _tokenize_command_impl(command: str) -> tuple[_ShellToken, ...] | None:
    """Split a shell command while preserving quoted text and operators."""

    tokens: list[_ShellToken] = []
    current: list[str] = []
    token_started = False
    quote: str | None = None
    index = 0

    def flush() -> None:
        nonlocal current, token_started
        if current or token_started:
            tokens.append(("".join(current), False))
            current = []
            token_started = False

    while index < len(command):
        char = command[index]

        if quote is not None:
            if quote == "'":
                if char == "'":
                    quote = None
                else:
                    current.append(char)
                index += 1
                continue

            if char == '"':
                quote = None
                index += 1
                continue
            if char == "\\":
                if index + 1 >= len(command):
                    return None
                current.append(command[index + 1])
                token_started = True
                index += 2
                continue
            if char == "`" or command.startswith("$(", index):
                return None
            current.append(char)
            token_started = True
            index += 1
            continue

        if char == "'":
            quote = "'"
            token_started = True
            index += 1
            continue
        if char == '"':
            quote = '"'
            token_started = True
            index += 1
            continue
        if char == "`" or command.startswith("$(", index):
            return None
        if char == "\\":
            if index + 1 >= len(command):
                return None
            current.append(command[index + 1])
            token_started = True
            index += 2
            continue
        if char == "#" and not token_started:
            while index < len(command) and command[index] != "\n":
                index += 1
            continue
        if char == "\n":
            flush()
            tokens.append(("\n", True))
            index += 1
            continue
        if char.isspace():
            flush()
            index += 1
            continue
        if char in "(){}":
            return None

        if char in "|;&<>":
            flush()

            if command.startswith("&&", index):
                operator, width = "&&", 2
            elif command.startswith("||", index):
                operator, width = "||", 2
            elif command.startswith("&>>", index):
                operator, width = "&>>", 3
            elif command.startswith("&>", index):
                operator, width = "&>", 2
            elif command.startswith(">>", index):
                operator, width = ">>", 2
            elif command.startswith(">&", index):
                operator, width = ">&", 2
            elif command.startswith("<>", index):
                operator, width = "<>", 2
            elif command.startswith("<&", index):
                operator, width = "<&", 2
            elif command.startswith("<<", index):
                operator, width = "<<", 2
            elif command.startswith(">|", index):
                operator, width = ">|", 2
            else:
                operator, width = char, 1

            tokens.append((operator, True))
            index += width
            continue

        current.append(char)
        token_started = True
        index += 1

    if quote is not None:
        return None

    flush()
    return tuple(tokens)


def _tokenize_command(command: str) -> tuple[_ShellToken, ...] | None:
    """Tokenize *command*, reusing one exact-text parse inside a scope."""

    cache = _PARSE_CACHE.get()
    if cache is not None and type(command) is str \
            and len(command) <= _PARSE_CACHE_MAX_CHARS:
        return cache[0](command)
    return _tokenize_command_impl(command)


CommandClass = Literal["read_only", "check"]

_NUMBER = re.compile(r"^\d+$")


def _short_flags(word: str, allowed: str) -> bool:
    """``-abc`` where every letter is allowed."""
    return (
        len(word) > 1 and word[0] == "-" and word[1] != "-"
        and all(char in allowed for char in word[1:])
    )


def _options_ok(
    words: list[str],
    *,
    flags: frozenset[str] = frozenset(),
    short: str = "",
    with_value: frozenset[str] = frozenset(),
    long_prefixes: tuple[str, ...] = (),
    positional: bool = True,
) -> bool:
    """Every option is listed; ``with_value`` options consume the next word."""
    index = 0
    while index < len(words):
        word = words[index]
        if word == "--":
            return positional or index == len(words) - 1
        if word.startswith("-") and word != "-":
            if word in with_value:
                if index + 1 >= len(words):
                    return False
                index += 2
                continue
            if word[:2] in with_value and len(word) > 2 and word[1] != "-":
                index += 1  # attached value, as in -A3 or -n20
                continue
            if not (
                word in flags
                or (short and _short_flags(word, short))
                or any(word.startswith(prefix) for prefix in long_prefixes)
            ):
                return False
        elif not positional:
            return False
        index += 1
    return True


def _ls(args: list[str]) -> bool:
    return _options_ok(args, short="aAlhRtrS1dFiG",
                       flags=frozenset({"--all", "--almost-all", "--human-readable"}),
                       long_prefixes=("--color=", "--sort="))


def _tree(args: list[str]) -> bool:
    return _options_ok(args, short="adfi", with_value=frozenset({"-L", "-I", "-P"}),
                       flags=frozenset({"--noreport", "--dirsfirst"}))


def _wc(args: list[str]) -> bool:
    return _options_ok(args, short="lwcm")


def _which(args: list[str]) -> bool:
    return _options_ok(args, short="a")


def _stat(args: list[str]) -> bool:
    return _options_ok(args, short="L", with_value=frozenset({"-c", "-f"}),
                       long_prefixes=("--format=",))


def _file(args: list[str]) -> bool:
    return _options_ok(args, short="biL")


def _pwd(args: list[str]) -> bool:
    return not args


_GREP_VALUE = frozenset({"-e", "-f", "-A", "-B", "-C", "-m"})


def _grep(args: list[str]) -> bool:
    # 11-18: -a/--text (search binary files as text) is read-only like the rest.
    return _options_ok(
        args, short="rRniIlLcvwxEFHhosqza", with_value=_GREP_VALUE,
        flags=frozenset({"--recursive", "--line-number", "--ignore-case",
                         "--files-with-matches", "--count", "--invert-match",
                         "--fixed-strings", "--extended-regexp", "--only-matching", "--text"}),
        long_prefixes=("--include=", "--exclude=", "--exclude-dir=", "--color=",
                       "--max-count=", "--context="),
    )


_RG_VALUE = frozenset({"-g", "-t", "-T", "-A", "-B", "-C", "-m", "-e", "-M",
                       "--glob", "--type", "--type-not", "--max-count", "--max-depth",
                       "--max-columns", "--sort", "--sortr", "--context"})


def _rg(args: list[str]) -> bool:
    # --pre/--pre-glob start a program per searched file and -z/--search-zip
    # start decompressors, so neither is listed.
    return _options_ok(
        args, short="niSFwcluvoHLs", with_value=_RG_VALUE,
        flags=frozenset({"--files", "--hidden", "--no-ignore", "--line-number",
                         "--no-heading", "--heading", "--ignore-case", "--smart-case",
                         "--fixed-strings", "--word-regexp", "--count", "--files-with-matches",
                         "--json", "--no-messages", "--multiline", "-uu", "-uuu"}),
        long_prefixes=("--glob=", "--type=", "--max-count=", "--max-depth=", "--color=",
                       "--sort=", "--context=", "--max-columns="),
    )


_FIND_PRIMARIES_WITH_VALUE = frozenset({
    "-name", "-iname", "-path", "-ipath", "-type", "-maxdepth", "-mindepth",
    "-newer", "-mtime", "-mmin", "-size", "-regex", "-iregex", "-user", "-perm",
})
_FIND_PRIMARIES = frozenset({"-print", "-print0", "-not", "-o", "-a", "-and", "-or",
                             "-empty", "-L", "-H", "-P", "!", "-prune", "-follow"})


def _find(args: list[str]) -> bool:
    # -exec/-execdir/-ok/-delete/-fprint* run programs or write, so they are
    # absent from both tables.
    index = 0
    while index < len(args):
        word = args[index]
        if word in _FIND_PRIMARIES_WITH_VALUE:
            if index + 1 >= len(args):
                return False
            index += 2
            continue
        if (word.startswith("-") or word == "!") and word not in _FIND_PRIMARIES:
            return False
        index += 1
    return True


_GIT_COMMON = ("--color=", "--format=", "--pretty=", "--date=", "--since=", "--until=",
               "--author=", "--grep=", "--unified=", "--stat=", "--abbrev=", "--diff-filter=",
               "--max-count=", "--porcelain=", "--untracked-files=", "--decorate=")
_GIT_FLAGS = {
    "status": frozenset({"--short", "--branch", "--porcelain", "--ignored", "--long",
                         "-uno", "-unormal", "-uall"}),
    "branch": frozenset({"-a", "-r", "-v", "-vv", "--all", "--remotes", "--list",
                         "--contains", "--merged", "--no-merged", "--points-at",
                         "--show-current", "--verbose"}),
    "diff": frozenset({"--stat", "--name-only", "--name-status", "--cached", "--staged",
                       "--no-color", "--word-diff", "--ignore-all-space", "--numstat",
                       "--shortstat", "--summary", "--check", "--no-index", "--patience",
                       "--minimal", "--histogram", "--no-ext-diff"}),
    "log": frozenset({"--oneline", "--stat", "--graph", "--decorate", "--all", "--name-only",
                      "--name-status", "--follow", "--reverse", "--no-merges", "--first-parent",
                      "--patch", "--no-color", "--shortstat", "--numstat", "--no-decorate",
                      "--abbrev-commit"}),
    "show": frozenset({"--stat", "--name-only", "--name-status", "--oneline", "--no-patch",
                       "--no-color", "--shortstat", "--numstat", "--summary", "--abbrev-commit"}),
}
_GIT_SHORT = {"status": "sbu", "branch": "arv", "diff": "wbU", "log": "pn", "show": "spU"}
_GIT_VALUE = {"status": frozenset(), "branch": frozenset(
    {"--contains", "--merged", "--no-merged", "--points-at", "--sort"}),
              "diff": frozenset({"-U"}),
              "log": frozenset({"-n", "-S", "-G", "--author", "--grep", "--since", "--until"}),
              "show": frozenset({"-U"})}


_P_GIT_REV_PARSE_FLAGS = frozenset({
    "--short", "--verify", "--abbrev-ref", "--show-toplevel", "--git-dir",
    "--absolute-git-dir", "--is-inside-work-tree", "--is-inside-git-dir",
    "--symbolic-full-name", "--all", "--quiet",
})


def _git(args: list[str]) -> bool:
    index = 0
    while index < len(args) and args[index].startswith("-"):
        # Only options that change where git looks. -c can set core.pager or
        # an external diff driver, so it is not listed.
        if args[index] == "-C" and index + 1 < len(args):
            index += 2
        elif args[index] in {"--no-pager", "--no-optional-locks"}:
            index += 1
        else:
            return False
    if index >= len(args):
        return False
    sub = args[index]
    if sub == "grep":
        return _git_grep(args[index + 1:])
    if sub == "fetch":
        return True
    if sub == "rev-parse":
        # RQ1_P_A2_READONLY_FS: rev-parse only reads refs and paths.
        if not settings.enabled("RQ1_P_A2_READONLY_FS"):
            return False
        rest = args[index + 1:]
        return _options_ok(rest, flags=_P_GIT_REV_PARSE_FLAGS, short="q",
                           long_prefixes=_GIT_COMMON + ("--short=",))
    if sub not in _GIT_FLAGS:
        return False
    if sub == "branch" and not settings.enabled("RQ1_A3_READONLY_REPEAT"):
        return False
    rest = [word for word in args[index + 1:]
            if not (sub == "log" and re.match(r"^-\d+$", word))]
    return _options_ok(rest, flags=_GIT_FLAGS[sub], short=_GIT_SHORT[sub],
                       with_value=_GIT_VALUE[sub], long_prefixes=_GIT_COMMON,
                       positional=sub != "branch")


def _git_grep(args: list[str]) -> bool:
    """``git grep`` reads the index or tree; its extra flags only choose where
    to look (``--cached``, ``--untracked``, ``--recurse-submodules`` …)."""
    return _options_ok(
        args, short="rRniIlLcvwxEFHhqz", with_value=_GREP_VALUE | frozenset({"--threads"}),
        flags=frozenset({"--recursive", "--line-number", "--ignore-case",
                         "--files-with-matches", "--count", "--invert-match",
                         "--fixed-strings", "--extended-regexp", "--only-matching",
                         "--word-regexp", "--cached", "--recurse-submodules",
                         "--no-index", "--untracked", "--exclude-standard",
                         "--full-name", "--textconv", "--no-textconv"}),
        long_prefixes=("--include=", "--exclude=", "--exclude-dir=", "--color=",
                       "--max-count=", "--context=", "--recurse-submodules="),
    )


def _ollama(args: list[str]) -> bool:
    """`ollama list|ls|ps|show` only enumerate local state; run/pull/rm are out."""
    return bool(args) and args[0] in {"list", "ls", "ps", "show"} and _options_ok(args[1:])


def _date(args: list[str]) -> bool:
    # -s/--set changes the clock.
    return all(word.startswith("+") or word in {"-u", "--utc", "-R", "-I"} for word in args)


def _jj(args: list[str]) -> bool:
    return (bool(args) and args[0] in {"st", "status", "log", "diff"}
            and not any(word.split("=", 1)[0] in {"--tool", "--config", "--config-file"}
                        for word in args[1:]))


def _any_args(args: list[str]) -> bool:
    return True


def _plain_files(args: list[str]) -> bool:
    return _options_ok(args, short="nAbsetvE")


def _nl(args: list[str]) -> bool:
    return _options_ok(args, with_value=frozenset({"-b", "-w", "-s"}))


def _head_tail_first(args: list[str]) -> bool:
    filtered = [word for word in args if not re.match(r"^-\d+$", word)]
    return _options_ok(filtered, with_value=frozenset({"-n", "-c"}))


_SED_PRINT = re.compile(r"\s*(?:(?:\d+|\$|/[^/]*/)(?:,(?:\d+|\$|/[^/]*/))?)p\s*")


def _sed_print(args: list[str]) -> bool:
    # sed -n with print-only scripts (line ranges or /pattern/, joined by ;), no -i.
    if not args or args[0] != "-n":
        return False
    rest = args[1:]
    return bool(rest) and all(_SED_PRINT.fullmatch(part) for part in rest[0].split(";")) and _options_ok(rest[1:])


def _ps(args: list[str]) -> bool:
    return _options_ok(args, short="aefuxwlo", with_value=frozenset({"-o", "-p"}))


def _jq(args: list[str]) -> bool:
    return not any(word in {"--rawfile", "--slurpfile"} for word in args)


_GH_READ = {"pr": {"view", "list", "diff", "checks", "status"}, "issue": {"view", "list", "status"},
            "run": {"view", "list"}, "repo": {"view"}, "release": {"view", "list"}, "workflow": {"view", "list"}}


def _gh(args: list[str]) -> bool:
    if args and args[0] == "api":
        forbidden = {"-X", "--method", "-f", "-F", "--field", "--raw-field", "--input"}
        return not any(word.split("=", 1)[0] in forbidden or word.startswith(("-X", "-f", "-F"))
                       for word in args[1:])
    return len(args) >= 2 and args[1] in _GH_READ.get(args[0], ()) and "--web" not in args


def _no_flag(*forbidden: str):
    table = set(forbidden)

    def check(args: list[str]) -> bool:
        return not any(word.split("=", 1)[0] in table for word in args)
    return check


def _sort_evidence(args: list[str]) -> bool:
    # -o/--output writes, including the attached ``-oout`` form.
    return not any(word == "--output" or word.startswith("--output=")
                   or word.startswith("-o") for word in args)


def _uniq_evidence(args: list[str]) -> bool:
    # A second positional argument is the output file.
    return sum(not word.startswith("-") for word in args) <= 1


_SED_WRITE_CMD = re.compile(r"(?:^|;)\s*[^\s;]*[wWe](?=\s+\S|\s*$)")


def _sed_stream(args: list[str]) -> bool:
    # sed without in-place flags streams its edits to stdout, unless a script
    # runs a ``w`` write or ``e`` exec command.
    return not any(
        word.startswith("--in-place") or
        (word.startswith("-") and not word.startswith("--") and "i" in word[1:])
        or _SED_WRITE_CMD.search(word) for word in args)


def _awk_stream(args: list[str]) -> bool:
    # gawk -i inplace and program text that shells out or redirects output.
    return not any(
        word == "-i" or word.startswith("--include") or "inplace" in word
        or "system(" in word or re.search(r"(?:print|printf)\b[^;}\n]*(?:>|\|)", word)
        for word in args)


def _xxd(args: list[str]) -> bool:
    # -r converts back (can write) and a second operand is an output file.
    operands = 0
    index = 0
    while index < len(args):
        word = args[index]
        if word in {"-r", "-revert"}:
            return False
        if word in {"-c", "-g", "-l", "-n", "-o", "-s"}:
            index += 1
        elif not word.startswith("-"):
            operands += 1
        index += 1
    return operands < 2


def _tar(args: list[str]) -> bool:
    if not args:
        return False
    letters = "".join(word.lstrip("-") for word in args
                      if word.startswith("-") and not word.startswith("--"))
    longs = {word.split("=", 1)[0] for word in args if word.startswith("--")}
    writes = bool(longs & {"--create", "--extract", "--get", "--append", "--update",
                           "--delete", "--concatenate", "--diff", "--compare"}) \
        or bool(set(letters) & set("cxruAWO"))
    first = args[0] if not args[0].startswith("-") else ""
    listing = "t" in letters or "--list" in longs or (first and "t" in first)
    return listing and not writes


def _unzip(args: list[str]) -> bool:
    return any(word in {"-l", "-Z", "-t", "--list", "--test"} or word.startswith("-l")
               for word in args)


_COMMAND_RULES = {
    "ls": _ls, "tree": _tree, "wc": _wc, "which": _which, "stat": _stat,
    "file": _file, "pwd": _pwd, "grep": _grep, "egrep": _grep, "fgrep": _grep,
    "rg": _rg, "find": _find, "git": _git, "dir": _ls, "ollama": _ollama,
    # 10-25 (V95): read-only programs seen in the GitHub benchmark traces.
    "date": _date, "echo": _any_args, "printf": _any_args, "uname": _any_args, "whoami": _any_args,
    "hostname": lambda args: not args, "id": _any_args, "basename": _any_args, "dirname": _any_args,
    "realpath": _any_args, "cat": _plain_files, "nl": _nl, "head": _head_tail_first, "tail": _head_tail_first,
    "sed": _sed_print, "ps": _ps, "pgrep": _any_args, "jq": _jq, "gh": _gh,
    "jj": _jj,
}
# Both callers share the command registry; E keeps its original argument scope.
_COMMAND_RULES = {name: (proof, False) for name, proof in _COMMAND_RULES.items()}
for _name in """
cat head tail less more nl grep egrep fgrep rg ag ack wc cut tr column rev fold
basename dirname realpath readlink pwd ls stat file du df which whereis whoami id
uname uptime ps pgrep lsof netstat ss echo printf true false : sleep diff cmp comm
md5sum sha1sum sha256sum shasum md5 hexdump od strings jq test [ printenv nproc
sw_vers type cd pushd popd export set
""".split():
    _proof, _ = _COMMAND_RULES.get(_name, (None, False))
    _COMMAND_RULES[_name] = (_proof, True)
_READ_ONLY = {name: proof for name, (proof, _) in _COMMAND_RULES.items() if proof is not None}


# fix1126-g N1-1: git fetch/pull move remote-tracking refs and FETCH_HEAD, so
# they are not read-only observations; a status/log/diff after them is not a
# repeat of the pre-fetch view.  (The effect layer already refuses fetch.)
def _git_subcommand(args: list[str]) -> str | None:
    index = 0
    while index < len(args) and args[index].startswith("-"):
        if args[index] == "-C" and index + 1 < len(args):
            index += 2
        elif args[index] in {"--no-pager", "--no-optional-locks"}:
            index += 1
        else:
            return None
    return args[index] if index < len(args) else None


_GIT_READ_ONLY_ORIG = _READ_ONLY["git"]


def _git_read_only(args: list[str]) -> bool:
    return _git_subcommand(args) not in {"fetch", "pull"} and _GIT_READ_ONLY_ORIG(args)


_READ_ONLY["git"] = _git_read_only
_POWERSHELL_READ_ONLY = frozenset({"get-content", "get-childitem", "get-item", "test-path",
                                  "select-string", "get-location", "get-date", "get-filehash"})

# Stream readers and file inspectors that cannot write by flag alone.  Only
# ``command_effect`` consults this table: they prove "no local state change" for
# the barrier path, while the narrower coverage table above decides what may
# also become a covered observation.
_EFFECT_STREAMS = {
    **_READ_ONLY,
    "sed": _sed_stream,
    "sort": _sort_evidence, "uniq": _uniq_evidence, "cut": _any_args, "tr": _any_args,
    "comm": _any_args, "column": _any_args, "rev": _any_args, "fold": _any_args,
    "od": _any_args, "hexdump": _any_args, "strings": _any_args, "diff": _any_args,
    "cmp": _any_args, "tac": _any_args, "expand": _any_args, "unexpand": _any_args,
    "pr": _any_args, "fmt": _any_args, "paste": _any_args, "join": _any_args,
    "zcat": _any_args, "zless": _any_args, "bzcat": _any_args, "xzcat": _any_args,
    "less": _any_args, "more": _any_args, "md5sum": _any_args, "sha1sum": _any_args,
    "sha256sum": _any_args, "shasum": _any_args, "md5": _any_args, "printenv": _any_args,
    "nproc": _any_args, "getconf": _any_args, "cal": _any_args, "sw_vers": _any_args,
    "type": _any_args, "whereis": _any_args, "readlink": _any_args, "du": _any_args,
    "df": _any_args, "ag": _any_args, "ack": _any_args, "nm": _any_args,
    "objdump": _any_args, "otool": _any_args, "readelf": _any_args, "size": _any_args,
    "ffprobe": _any_args, "identify": _any_args, "mediainfo": _any_args,
    "pdfinfo": _any_args, "zipinfo": _any_args, "iconv": _no_flag("-o", "--output"),
    "xxd": _xxd, "yq": _no_flag("-i", "--inplace", "-I"),
    "awk": _awk_stream, "gawk": _awk_stream, "tar": _tar, "unzip": _unzip,
    "7z": lambda args: bool(args) and args[0] in {"l", "t", "i"},
    "7za": lambda args: bool(args) and args[0] in {"l", "t", "i"},
}


# Prefixes that only run the command after them.
_WRAPPERS = {"rtk": 0, "time": 0, "nice": 0, "timeout": 1}


def _head_tail(args: list[str]) -> bool:
    filtered = [word for word in args if not re.match(r"^-\d+$", word)]
    return _options_ok(filtered, with_value=frozenset({"-n", "-c"}), positional=False)


def _sort(args: list[str]) -> bool:
    # -o writes its output file.
    return _options_ok(args, short="rnuhfV", with_value=frozenset({"-k", "-t"}),
                       positional=False)


def _uniq(args: list[str]) -> bool:
    # A second positional argument is an output file.
    return _options_ok(args, short="cdu", positional=False)


def _cut(args: list[str]) -> bool:
    return _options_ok(args, with_value=frozenset({"-d", "-f", "-c", "-b"}), positional=False)


# Read-only filters allowed only after a pipe; as a first command they read
# a file, which is A5's job.
_PIPE_FILTERS = {
    "head": _head_tail, "tail": _head_tail, "sort": _sort, "uniq": _uniq, "cut": _cut,
    "wc": _wc, "grep": _grep, "egrep": _grep, "fgrep": _grep, "rg": _rg,
    "sed": _sed_print,
}

# Test and check commands. They are observations for A.2, but RQ1 still
# treats them as changing unknown state (D10). Options that rewrite files
# disqualify them.
_FIXING_OPTIONS = frozenset({"--fix", "--write", "-u", "--update-snapshots",
                             "--snapshot-update", "--fix-dry-run", "--unsafe-fixes",
                             "--autofix", "-w", "--update", "--in-place", "-i"})
_CHECK_HEADS = {
    ("pytest",): None, ("py.test",): None, ("mypy",): None, ("flake8",): None,
    ("pyright",): None, ("jest",): None, ("eslint",): None,
    ("go", "test"): None, ("go", "vet"): None,
    ("cargo", "test"): None, ("cargo", "check"): None, ("cargo", "clippy"): None,
    ("npm", "test"): None, ("npm", "run", "test"): None, ("yarn", "test"): None,
    ("pnpm", "test"): None, ("vitest", "run"): None,
    ("ruff", "check"): None,
    ("tsc",): "--noEmit", ("black",): "--check", ("prettier",): "--check",
    ("cargo", "fmt"): "--check",
}
_CHECK_LAUNCHERS = (("python", "-m"), ("python3", "-m"), ("npx",), ("uv", "run"),
                    ("poetry", "run"))


# Package-manager lint scripts are checks under RQ1_P_A1_SPECSTORY_STATUS: the
# same heads as ``eslint`` above, without the fixing options below.
_P_LINT_HEADS = {
    ("npm", "lint"): None, ("npm", "run", "lint"): None,
    ("yarn", "lint"): None, ("pnpm", "lint"): None,
    ("pnpm", "run", "lint"): None,
}


def _check_command(words: list[str]) -> bool:
    if words:
        executable = words[0].replace("\\", "/").rsplit("/", 1)[-1]
        words = [executable.removesuffix(".exe")] + words[1:]
    for launcher in _CHECK_LAUNCHERS:
        if tuple(words[:len(launcher)]) == launcher:
            words = words[len(launcher):]
            break
    if words:
        words = [words[0].replace("\\", "/").rsplit("/", 1)[-1]] + words[1:]
    heads = _CHECK_HEADS
    if settings.enabled("RQ1_P_A1_SPECSTORY_STATUS"):
        heads = {**_CHECK_HEADS, **_P_LINT_HEADS}
    for head, required in heads.items():
        if tuple(words[:len(head)]) != head:
            continue
        rest = words[len(head):]
        if any(word in _FIXING_OPTIONS or word.startswith("--fix") for word in rest):
            return False
        return required is None or required in rest
    return False


_STDERR_REDIRECT = re.compile(r"2>(?:&1|[ \t]*/dev/null)(?=$|[\s|&;<>])")


def _strip_stderr_redirects_impl(command: str) -> str:
    """Strip only literal stderr forms outside quotes and escaped words."""
    parts: list[str] = []
    quote: str | None = None
    boundary = True
    index = 0
    while index < len(command):
        char = command[index]
        if char == "\\" and quote != "'":
            parts.append(command[index:index + 2])
            index += 2
            boundary = False
            continue
        if quote is not None:
            if char == quote:
                quote = None
        elif char in {"'", '"'}:
            quote = char
        elif boundary and (match := _STDERR_REDIRECT.match(command, index)):
            parts.append(" ")
            index = match.end()
            boundary = False
            continue
        parts.append(char)
        boundary = quote is None and char.isspace()
        index += 1
    return "".join(parts)


def without_stderr_redirects(command: str) -> str:
    """Strip stderr redirects, reusing one exact-text pass inside a scope."""

    cache = _PARSE_CACHE.get()
    if cache is not None and type(command) is str \
            and len(command) <= _PARSE_CACHE_MAX_CHARS:
        return cache[1](command)
    return _strip_stderr_redirects_impl(command)


@contextlib.contextmanager
def online_parse_cache() -> Iterator[_ParseCache]:
    """Give one online step a private, bounded cache for the pure parsers.

    Two ``lru_cache`` wrappers are created per scope, so no parse is shared
    with another step, request or session.  The context token is reset on
    every exit path, including an exception, leaving offline callers on the
    original implementation.  Usable directly as a decorator.
    """

    cache: _ParseCache = (
        functools.lru_cache(maxsize=_PARSE_CACHE_MAX_ENTRIES)(
            _tokenize_command_impl
        ),
        functools.lru_cache(maxsize=_PARSE_CACHE_MAX_ENTRIES)(
            _strip_stderr_redirects_impl
        ),
    )
    token = _PARSE_CACHE.set(cache)
    try:
        yield cache
    finally:
        _PARSE_CACHE.reset(token)


def _segments(command: str, *, sequences: bool = False,
              semicolons: bool = False) -> list[list[list[str]]] | None:
    """``&&``-joined segments, each a ``|`` pipeline of word lists.

    With ``sequences``, ``;`` and ``||`` also separate segments (only for classifying a
    command, where every segment must be read-only either way).
    With ``semicolons``, only ``;`` and newlines separate segments —
    sequential reads where every listed stage still ran (``||`` is not
    sequential: its right side is conditional).
    """
    tokens = _tokenize_command(without_stderr_redirects(command).strip())
    if not tokens:
        return None
    segments: list[list[list[str]]] = [[[]]]
    for index, (value, is_operator) in enumerate(tokens):
        if not is_operator:
            segments[-1][-1].append(value)
        elif value == "&&" or (sequences and value in {";", "||", "\n"}) \
                or (semicolons and value in {";", "\n"}):
            if value == "\n" and not segments[-1][-1]:
                continue
            if value == ";" and index == len(tokens) - 1 and segments[-1][-1]:
                continue
            segments.append([[]])
        elif value == "|":
            segments[-1].append([])
        else:
            return None
    if any(not stage for segment in segments for stage in segment):
        return None
    return segments


def _unwrapped(stage: list[str]) -> list[str]:
    """The stage without leading wrappers that only run the rest (``rtk``, ``time``, ``timeout 30``)."""
    while stage:
        stripped = _without_assignments(stage)
        if stripped is not stage:
            stage = stripped
        elif stage[0] in _WRAPPERS and len(stage) > 1 + _WRAPPERS[stage[0]]:
            stage = stage[1 + _WRAPPERS[stage[0]]:]
        else:
            break
    return stage


def _without_assignments(stage: list[str]) -> list[str]:
    while stage and re.match(r"^[A-Za-z_][A-Za-z_0-9]*=", stage[0]):
        stage = stage[1:]
    return stage


def _check_stage(stage: list[str]) -> list[str]:
    unwrapped = _unwrapped(stage)
    prefix = stage[:len(stage) - len(unwrapped)]
    return unwrapped if any(re.match(r"^[A-Za-z_][A-Za-z_0-9]*=", word) for word in prefix) else stage


def _is_cd(stage: list[str]) -> bool:
    return stage[0] == "cd" and len(stage) == 2


_SCOPE_SUBCOMMANDS = {
    "brew": "list info config outdated search deps leaves",
    "docker": "ps images logs inspect info stats top port history version",
    "kubectl": "get describe logs top api-resources explain cluster-info version",
    "pm2": "list ls status jlist show describe logs info prettylist",
    "launchctl": "list print",
    "systemctl": "status is-active is-enabled list-units list-unit-files show cat",
    "go": "env list doc",
    "cargo": "tree metadata",
    "uv": "tree",
}
_SCOPE_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*=")
_SCOPE_INFO = frozenset("--version -v -V version -version --help help".split())


def _scope_subcommand(args: list[str]) -> tuple[str, list[str]]:
    index = next((i for i, word in enumerate(args) if not word.startswith("-")), len(args))
    return (args[index], args[index + 1:]) if index < len(args) else ("", [])


def _scope_script_writes(args: list[str]) -> bool:
    return any(word.startswith("--fix") or word in {
        "--write", "-u", "--update", "--updateSnapshot", "--update-snapshots",
    } for word in args)


def _scope_git(args: list[str]) -> bool:
    if _git(args):
        return True
    if any(word == "--output" or word.startswith("--output=") for word in args):
        return False
    while args and args[0].startswith("-"):
        if args[0] in {"-C", "-c"} and len(args) > 1:
            args = args[2:]
        elif args[0] in {"--no-pager", "-P"} or args[0].startswith(("--git-dir=", "--work-tree=")):
            args = args[1:]
        else:
            return False
    sub, rest = _scope_subcommand(args)
    if sub in {"status", "diff", "log", "show", "blame", "grep", "describe", "shortlog",
               "cat-file", "rev-parse", "rev-list", "merge-base", "name-rev", "for-each-ref",
               "count-objects", "check-ignore", "ls-files", "ls-tree", "ls-remote", "var", "help", "version"}:
        return True
    if sub == "branch":
        forbidden = {"-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy",
                     "-u", "--set-upstream-to", "--unset-upstream", "-f", "--force"}
        return all(word.startswith("-") and word.split("=", 1)[0] not in forbidden for word in rest)
    if sub == "tag":
        return not any(not word.startswith("-") for word in rest) or any(word in {"-l", "--list"} for word in rest)
    if sub == "remote":
        return not rest or rest == ["-v"] or _scope_subcommand(rest)[0] in {"show", "get-url"}
    if sub == "config":
        forbidden = {"--unset", "--unset-all", "--remove-section", "--rename-section",
                     "--add", "--replace-all", "-e", "--edit"}
        if (any(word.split("=", 1)[0] in forbidden for word in rest)
                or _scope_subcommand(rest)[0] in {"set", "unset", "rename-section", "remove-section", "edit"}):
            return False
        return (any(word in {"--get", "--get-all", "--get-regexp", "--list", "-l"} for word in rest)
                or len([word for word in rest if not word.startswith("-")]) == 1)
    if sub in {"stash", "worktree", "reflog"}:
        return _scope_subcommand(rest)[0] in {"stash": {"list", "show"}, "worktree": {"list"}, "reflog": {"", "show"}}[sub]
    return False


def _scope_curl(args: list[str]) -> bool:
    outputs = {"-o", "--output", "-D", "--dump-header", "-c", "--cookie-jar",
               "--trace", "--trace-ascii", "--libcurl", "--stderr", "--etag-save"}
    index = 0
    while index < len(args):
        word = args[index]
        if (word.split("=", 1)[0] in {"-d", "-F", "-T", "--upload-file", "--json", "-O", "-K", "--config"}
                or word.startswith(("--data", "--form", "--remote-name"))
                or any(word.startswith(flag) for flag in ("-d", "-F", "-T", "-K", "-O"))):
            return False
        option, equals, value = word.partition("=")
        attached = word.startswith(("-X", "-o", "-D", "-c")) and len(word) > 2
        if not attached and re.fullmatch(r"-[A-Za-z]{2,}", word):
            flags = word[1:]
            if (any(flag in flags for flag in "OdFTKcX")
                    or "o" in flags[:-1] or "D" in flags[:-1]):
                return False
            if flags[-1] in {"o", "D"}:
                index += 1
                if index >= len(args) or args[index] not in {"/dev/null", "-"}:
                    return False
        elif option in outputs | {"-X", "--request"} or attached:
            request = option in {"-X", "--request"} or word.startswith("-X")
            if not equals:
                if attached:
                    value = word[2:]
                else:
                    index += 1
                    if index >= len(args):
                        return False
                    value = args[index]
            if value not in ({"GET", "HEAD"} if request else {"/dev/null", "-"}):
                return False
        index += 1
    return True


def _scope_python_check(args: list[str]) -> bool:
    """Recognize inline import/print checks without executing their code."""
    while args and args[0] in {"-B", "-I", "-E", "-s", "-S", "-u"}:
        args = args[1:]
    if len(args) != 2 or args[0] != "-c":
        return False
    try:
        body = ast.parse(args[1]).body
    except (SyntaxError, ValueError, RecursionError):
        return False
    sys_names: set[str] = set()
    for statement in body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            for alias in statement.names:
                name = alias.asname or alias.name.split(".")[0]
                if name == "print" or alias.name == "*":
                    return False
                sys_names.discard(name)
                if isinstance(statement, ast.Import) and alias.name == "sys":
                    sys_names.add(name)
            continue
        if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
            return False
        call = statement.value
        if call.keywords:
            return False
        if isinstance(call.func, ast.Name) and call.func.id == "print":
            pure = (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.UnaryOp,
                    ast.BinOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.operator,
                    ast.unaryop, ast.boolop, ast.cmpop, ast.Load)
            if all(isinstance(node, pure) for arg in call.args for node in ast.walk(arg)):
                continue
            return False
        func = call.func
        if (isinstance(func, ast.Attribute) and func.attr in {"append", "insert"}
                and isinstance(func.value, ast.Attribute) and func.value.attr == "path"
                and isinstance(func.value.value, ast.Name) and func.value.value.id in sys_names):
            values = call.args
            if func.attr == "insert":
                if not values or not isinstance(values[0], ast.Constant) or not isinstance(values[0].value, int):
                    return False
                values = values[1:]
            if len(values) == 1 and isinstance(values[0], ast.Constant) and isinstance(values[0].value, str):
                continue
        return False
    return bool(body)


def _scope_segment(words: list[str]) -> Literal["read_only", "check"] | None:
    while words and _SCOPE_ASSIGNMENT.match(words[0]):
        words = words[1:]
    if not words:
        return "read_only"
    program, args = posixpath.basename(words[0]), words[1:]
    if program in {"time", "timeout", "xargs", "env"}:
        if program == "env":
            while args:
                if args[0] == "-u" and len(args) > 1:
                    args = args[2:]
                elif _SCOPE_ASSIGNMENT.match(args[0]):
                    args = args[1:]
                else:
                    break
        elif program in {"timeout", "xargs"}:
            with_value = ({"-k", "--kill-after", "-s", "--signal"} if program == "timeout" else
                          {"-a", "--arg-file", "-d", "--delimiter", "-E", "-I", "-L", "-n", "-P", "-s",
                           "--eof", "--replace", "--max-lines", "--max-args", "--max-procs", "--max-chars"})
            while args and args[0].startswith("-"):
                if args[0] in with_value:
                    if len(args) < 2:
                        return None
                    args = args[2:]
                else:
                    args = args[1:]
            if program == "timeout":
                if not args:
                    return None
                args = args[1:]
        if not args and program in {"time", "timeout"}:
            return None
        return _scope_segment(args)
    if program == "command":
        return "read_only" if args and args[0] in {"-v", "-V"} else None
    if len(args) == 1 and args[0] in _SCOPE_INFO:
        return "read_only"
    if program == "xxd":
        operands = 0
        index = 0
        while index < len(args):
            word = args[index]
            if word in {"-r", "-revert"}:
                return None
            if word in {"-c", "-g", "-l", "-n", "-o", "-s"}:
                index += 1
            elif not word.startswith("-"):
                operands += 1
            index += 1
        return "read_only" if operands < 2 else None
    if _COMMAND_RULES.get(program, (None, False))[1]:
        return "read_only"
    if program in {"date", "hostname", "tree", "sort", "uniq", "find", "sed", "awk", "gawk"}:
        forbidden = {
            "date": {"-s", "--set"}, "tree": {"-o"}, "sort": {"-o", "--output"},
            "find": {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"},
        }.get(program, set())
        if any(word.split("=", 1)[0] in forbidden for word in args):
            return None
        attached = {"date": "-s", "tree": "-o", "sort": "-o"}.get(program)
        if attached and any(word.startswith(attached) for word in args):
            return None
        if program == "hostname" and any(not word.startswith("-") for word in args):
            return None
        if program == "uniq" and sum(not word.startswith("-") for word in args) > 1:
            return None
        if program == "sed" and any(
            word.startswith(("-i", "--in-place"))
            or word.startswith("-") and not word.startswith("--") and "i" in word for word in args
        ):
            return None
        if program in {"awk", "gawk"} and any(
            word == "-i" or word.startswith("--include") or "inplace" in word
            or "system(" in word or re.search(r"(?:print|printf)\b[^;}\n]*(?:>|\|)", word) for word in args
        ):
            return None
        return "read_only"
    if program == "git":
        return "read_only" if _scope_git(args) else None
    if program == "curl":
        return "read_only" if _scope_curl(args) else None
    if program in {"python", "python3"} and _scope_python_check(args):
        return "check"
    if program in {"python", "python3"} and args[:2] == ["-m", "pip"]:
        program, args = "pip", args[2:]
    if program == "uv" and args[:1] == ["pip"]:
        program, args = "pip", args[1:]
    sub, rest = _scope_subcommand(args)
    if program in {"pip", "pip3"}:
        return "read_only" if sub in {"list", "show", "freeze", "check"} else None
    if program in {"npm", "pnpm", "yarn"}:
        if sub in {"ls", "list", "ll", "la", "view", "info", "show", "v", "outdated", "root", "prefix", "help", "search", "explain", "why"}:
            return "read_only"
        if (sub == "audit" and "fix" not in rest
                or sub == "config" and _scope_subcommand(rest)[0] in {"get", "list", "ls"}
                or sub == "pkg" and _scope_subcommand(rest)[0] == "get"):
            return "read_only"
        script = _scope_subcommand(rest)[0] if sub in {"run", "run-script"} else sub if program != "npm" else ""
        if "fix" not in script and (script in {"lint", "typecheck", "type-check", "check", "tsc"}
                                    or script.startswith("test") or script.endswith(":check")):
            script_args = _scope_subcommand(rest)[1] if sub in {"run", "run-script"} else rest
            if _scope_script_writes(script_args):
                return None
            return "check"
        return None
    if program == "knip" or program == "npx" and sub == "knip":
        return None if any(word.startswith("--fix") for word in args) else "check"
    if program == "gh":
        if sub == "api":
            forbidden = {"-X", "--method", "-f", "-F", "--field", "--raw-field", "--input"}
            return None if any(word.split("=", 1)[0] in forbidden or word.startswith(("-X", "-f", "-F")) for word in rest) else "read_only"
        if (sub == "search" or sub == "auth" and _scope_subcommand(rest)[0] == "status"
                or sub in {"pr", "issue", "repo", "run", "release", "workflow"}
                and _scope_subcommand(rest)[0] in {"view", "list", "diff", "checks", "status"}):
            return "read_only"
        return None
    if program == "docker" and sub == "compose":
        return "read_only" if _scope_subcommand(rest)[0] in {"ps", "logs", "config", "ls", "images", "top", "version"} else None
    if program == "kubectl" and sub == "config":
        return "read_only" if _scope_subcommand(rest)[0] in {"view", "current-context", "get-contexts"} else None
    if program == "pio":
        return "read_only" if (sub == "pkg" and _scope_subcommand(rest)[0] in {"search", "list", "show"}
                               or sub == "system" and _scope_subcommand(rest)[0] == "info") else None
    if program == "go" and sub == "env" and any(word in {"-w", "-u"} for word in rest):
        return None
    return "read_only" if sub in _SCOPE_SUBCOMMANDS.get(program, "").split() else None


def _scope_command_class(command: str | None) -> Literal["read_only", "check"] | None:
    kind = _evidence_command_class(command)
    if kind is not None and kind != "check":
        return kind
    if not command:
        return None
    command = without_stderr_redirects(re.sub(r"\\\r?\n", " ", command))
    tokens = _tokenize_command(command)
    if tokens is None:
        return None
    segments: list[list[str]] = [[]]
    index = 0
    while index < len(tokens):
        word, operator = tokens[index]
        if not operator:
            segments[-1].append(word)
        elif word in {"&&", "||", ";", "|", "\n"}:
            segments.append([])
        elif word in {">", ">>", "&>", "&>>", ">|", "<"}:
            index += 1
            if index >= len(tokens) or tokens[index][1] or (word != "<" and tokens[index][0] != "/dev/null"):
                return None
        else:
            return None
        index += 1
    kinds = [_scope_segment(words) for words in segments]
    if kind == "check":
        segments = [_check_stage(words) for words in segments]
        return None if any(words and posixpath.basename(words[0]) in {"npm", "pnpm", "yarn"}
                           and _scope_script_writes(words[1:]) for words in segments) else kind
    if None in kinds:
        return None
    return "check" if "check" in kinds else "read_only"


def classify_command(command: str | None, *, scope: str = "evidence") -> CommandClass | None:
    """Shared command classification, retaining each caller's argument scope."""
    return _scope_command_class(command) if scope == "e" else _evidence_command_class(command)


# ---------------------------------------------------------------------------
# Effect classification used by the evidence path (call_evidence).
#
# ``command_effect`` answers "did this action change state" with three provable
# classes: ``read_only`` (a local read, safe to expose as an observation),
# ``remote`` (provably no local state change but not a stable observation:
# remote reads, process/task state, sleeps, bookkeeping) and ``check``.
# Everything else is ``None``.  ``remote`` must never become a covered
# observation: remote and process state changes underneath a stable signature,
# which is what made an earlier ``gh api graphql`` read-only classification
# produce polling false positives.
# ---------------------------------------------------------------------------

_EffectClass = Literal["read_only", "remote", "check", "none"]

_HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z_0-9]*)\1")
_SUBST_DEPTH = 2


def _extract_heredocs(command: str) -> tuple[str, dict[str, str]] | None:
    """Pull ``<<'EOF' ... EOF`` bodies out, leaving ``<<HB0`` markers behind."""
    bodies: dict[str, str] = {}
    out: list[str] = []
    lines = command.split("\n")
    index = 0
    marker = 0
    while index < len(lines):
        line = lines[index]
        scan = 0
        rebuilt = line
        while True:
            match = _HEREDOC.search(rebuilt, scan)
            if match is None:
                break
            quoted, delimiter = match.group(1), match.group(2)
            body_lines: list[str] = []
            closed = False
            index += 1
            while index < len(lines):
                candidate = lines[index]
                if candidate.lstrip("\t") == delimiter:
                    closed = True
                    break
                body_lines.append(candidate)
                index += 1
            if not closed:
                return None
            name = f"HB{marker}"
            marker += 1
            bodies[name] = "" if quoted else "\n".join(body_lines)
            # Quoted delimiters make the body literal text; unquoted ones can
            # run substitutions, so the body itself must classify.
            bodies[name + "!q"] = "1" if quoted else ""
            rebuilt = rebuilt[:match.start()] + "<<" + name + rebuilt[match.end():]
            scan = match.start() + 2 + len(name)
        out.append(rebuilt)
        index += 1
    return "\n".join(out), bodies


def _match_paren(command: str, open_index: int) -> int | None:
    """Index of the ``)`` matching the ``(`` at ``open_index`` (quote aware)."""
    depth = 1
    index = open_index + 1
    quote: str | None = None
    while index < len(command):
        char = command[index]
        if char == "\\" and quote != "'":
            index += 2
            continue
        if quote is not None:
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "'\"":
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _substitute_readonly(command: str, depth: int) -> str | None:
    """Replace ``$(...)``/`` `...` `` spans whose inner command provably keeps
    no side effect with a placeholder word; fail when one cannot be proven."""
    out: list[str] = []
    index = 0
    quote: str | None = None
    while index < len(command):
        char = command[index]
        if char == "\\" and quote != "'":
            out.append(command[index:index + 2])
            index += 2
            continue
        if quote == "'":
            out.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if char == '"':
            quote = None if quote == '"' else '"'
            out.append(char)
            index += 1
            continue
        if char == "`":
            close = command.find("`", index + 1)
            if close < 0:
                return None
            inner = command[index + 1:close]
            if depth >= _SUBST_DEPTH or command_effect(inner, _depth=depth + 1) in {None, "check"}:
                return None
            out.append("__SUB_OK__")
            index = close + 1
            continue
        if command.startswith("$(", index):
            close = _match_paren(command, index + 1)
            if close is None:
                return None
            inner = command[index + 2:close]
            if depth >= _SUBST_DEPTH or command_effect(inner, _depth=depth + 1) in {None, "check"}:
                return None
            out.append("__SUB_OK__")
            index = close + 1
            continue
        out.append(char)
        index += 1
    if quote is not None:
        return None
    return "".join(out)


_REDIRECT_WRITE = frozenset({">", ">>", "&>", "&>>", ">|", "<>", ">&"})
_NULL_TARGETS = frozenset({"/dev/null", "nul", "NUL", "/dev/stdout", "/dev/stderr", "-"})


def _effect_segments(command: str, bodies: dict[str, str]) -> list[list[dict]] | None:
    """Segments like ``_segments`` plus redirect tracking; ``&`` separates too.

    Each stage is ``{"words": [...], "wrote": bool, "heredoc": str|None}``.
    ``2>``, ``>`` to a real file and ``<>`` mark the stage as writing; fd dup
    (``>&2``), null devices, input redirects and heredocs do not.
    """
    tokens = _tokenize_command(command)
    if tokens is None:
        return None
    segments: list[list[dict]] = [[{"words": [], "wrote": False, "heredoc": None}]]
    index = 0
    while index < len(tokens):
        value, operator = tokens[index]
        stage = segments[-1][-1]
        if not operator:
            stage["words"].append(value)
        elif value in {"&&", "||", ";", "\n"}:
            if not stage["words"]:
                return None
            segments.append([{"words": [], "wrote": False, "heredoc": None}])
        elif value == "|":
            if not stage["words"]:
                return None
            segments[-1].append({"words": [], "wrote": False, "heredoc": None})
        elif value in {"<", "<&", "<<"} or value in _REDIRECT_WRITE:
            # A bare fd number word before the operator is the descriptor.
            if stage["words"] and re.fullmatch(r"\d+", stage["words"][-1]):
                stage["words"].pop()
            index += 1
            if index >= len(tokens) or tokens[index][1]:
                return None
            target = tokens[index][0]
            if value == "<<":
                if target not in bodies:
                    return None
                stage["heredoc"] = bodies[target]
            elif value == "<":
                pass
            elif value == "<&":
                # fd duplication onto stdin is exotic; keep it unproven.
                return None
            elif value == ">&" and re.fullmatch(r"\d+", target):
                pass
            elif target not in _NULL_TARGETS:
                stage["wrote"] = True
        else:
            return None
        index += 1
    while segments and all(not stage["words"] for stage in segments[-1]):
        # A trailing ``;``/``\n`` leaves an empty final segment.
        segments.pop()
    if any(not stage["words"] for segment in segments for stage in segment):
        return None
    return segments


_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*=")
_NONE_HEADS = frozenset("""
cd pushd popd dirs sleep true false : test [ [[ export set unset readonly local
declare typeset umask shopt setopt alias unalias hash exit return shift wait
disown read clear tput history fc times getopts bind
""".split())
_KEYWORD_SKIP = frozenset({"done", "fi", "esac", "{", "}"})
_KEYWORD_PREFIX = frozenset({"do", "then", "else"})
_KEYWORD_CONDITION = frozenset({"if", "elif", "while", "until"})


_WRAP_VALUE = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "-T", "-D", "-R", "--user", "--group",
             "--chdir", "--role", "--type", "--host"},
    "doas": {"-u", "-C"},
    "chrt": {"-p"},
    "ionice": {"-c", "-n", "-p"},
    "taskset": {"-c"},
}


def _split_wrapper(stage: list[str]) -> list[str] | None:
    """Strip one leading wrapper word; ``None`` when the words do not continue."""
    if not stage:
        return None
    head = stage[0].replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".exe").casefold()
    if head == "!":
        return stage[1:] or None
    if head == "env":
        index = 1
        while index < len(stage):
            word = stage[index]
            if word == "--":
                index += 1
                break
            if word in {"-u", "--unset"} and index + 1 < len(stage):
                index += 2
            elif word in {"-i", "--ignore-environment", "-0", "--null"} or _ASSIGNMENT.match(word):
                index += 1
            elif word.startswith("-S") or word.startswith("--split-string"):
                index += 1
            else:
                break
        return stage[index:] or None
    if head in {"nohup", "sudo", "doas", "stdbuf", "chrt", "ionice", "taskset", "builtin", "exec"}:
        value_flags = _WRAP_VALUE.get(head, set())
        index = 1
        while index < len(stage) and stage[index].startswith("-"):
            word = stage[index]
            if word in value_flags:
                index += 2
            elif head == "stdbuf" and word[:2] in {"-o", "-e", "-i"}:
                index += 1
            elif word in {"-c", "-s", "-i"} and head == "sudo":
                return []
            else:
                index += 1
        return stage[index:] or None
    if head == "command":
        if len(stage) >= 3 and stage[1] in {"-v", "-V"}:
            return ["true"]
        return stage[1:] or None
    if head in _WRAPPERS:
        return stage[1 + _WRAPPERS[head]:] or None if len(stage) > 1 + _WRAPPERS[head] else None
    if head == "xargs":
        index = 1
        with_value = {"-a", "--arg-file", "-d", "--delimiter", "-E", "-I", "-L", "-n", "-P", "-s",
                      "--eof", "--replace", "--max-lines", "--max-args", "--max-procs", "--max-chars"}
        while index < len(stage) and stage[index].startswith("-"):
            word = stage[index].split("=", 1)[0]
            if word in with_value:
                index += 1 if "=" in stage[index] else 2
            elif stage[index].startswith("-I"):
                index += 1
            else:
                index += 1
        return stage[index:] or None
    if head == "uv" and stage[1:2] == ["run"]:
        sync_free = any(word in {"--no-sync", "--frozen", "--locked", "--isolated", "--offline",
                               "--no-project", "--active"} for word in stage[2:])
        index = 2
        while index < len(stage) and stage[index].startswith("-"):
            word = stage[index].split("=", 1)[0]
            if word in {"--with", "--with-requirements", "-r", "--requirements"}:
                return []
            index += 2 if word in {"-p", "--python", "--python-preference", "--directory",
                                   "--project", "--config-file"} and "=" not in stage[index] else 1
        # ``uv run`` without a sync-suppressing flag may resolve the env; let the
        # check classifier still see ``uv run pytest`` whole.
        return stage[index:] if sync_free else stage
    if head in {"conda", "micromamba", "mamba"} and stage[1:2] == ["run"]:
        index = 2
        while index < len(stage) and stage[index].startswith("-"):
            index += 2 if stage[index] in {"-n", "--name", "-p", "--prefix", "--cwd"} else 1
        return stage[index:] or None
    if head == "mise" and stage[1:2] in (["exec"], ["x"]):
        rest = stage[2:]
        while rest and rest[0].startswith("-") and rest[0] != "--":
            rest = rest[2:] if rest[0] in {"-n", "--jobs", "--env"} else rest[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        return rest or None
    if head == "poetry" and stage[1:2] == ["run"]:
        return stage[2:] or None
    if head == "npx" or head in {"npm", "pnpm"} and stage[1:2] == ["exec"] \
            or head == "bunx" or head == "bun" and stage[1:2] == ["x"] \
            or head in {"pnpm", "yarn"} and stage[1:2] in (["dlx"], ["exec"], ["x"]):
        index = 2 if head != "npx" and head != "bunx" else 1
        while index < len(stage) and stage[index].startswith("-"):
            word = stage[index].split("=", 1)[0]
            if word == "-c":
                return []
            index += 2 if word in {"-p", "--package", "--", "-b", "--bin"} and "=" not in stage[index] else 1
        return stage[index:] or None
    if head in {"sh", "bash", "zsh", "dash", "ash", "ksh"}:
        index = 1
        while index < len(stage) and stage[index].startswith("-"):
            if stage[index] == "-c":
                return ["\x00sh-c", stage[index + 1]] if index + 1 < len(stage) else []
            index += 1
        return []
    if head in {"pwsh", "powershell"}:
        index = 1
        while index < len(stage):
            word = stage[index].casefold()
            if word in {"-command", "-c"}:
                return ["\x00pwsh", stage[index + 1]] if index + 1 < len(stage) else []
            if word in {"-file", "-f", "-encodedcommand", "-ec", "-e"}:
                return []
            index += 2 if word in {"-executionpolicy", "-windowstyle", "-wd", "-workingdirectory"} else 1
        return []
    if head == "cmd":
        index = 1
        while index < len(stage):
            word = stage[index].casefold()
            if word in {"/c", "/k"}:
                inner = " ".join(stage[index + 1:])
                return ["\x00sh-c", inner] if inner.strip() else []
            if word in {"/d", "/s", "/q", "/v", "/e", "/a", "/u"}:
                index += 1
            else:
                return []
        return []
    if head == "nix-shell":
        if "--run" in stage:
            pivot = stage.index("--run")
            return ["\x00sh-c", stage[pivot + 1]] if pivot + 1 < len(stage) else []
        return []
    return stage


def _python_stage_effect(args: list[str], heredoc: str | None) -> _EffectClass | None:
    """``python*`` invocations whose bodies can be proven read-only."""
    from src.engine.semantics.script_readonly import python_script_readonly
    index = 0
    while index < len(args) and args[index].startswith("-") and args[index] != "-":
        word = args[index]
        if word == "-m" or not re.fullmatch(r"-[BEIPqOsuV]*|--\S+", word):
            break
        index += 2 if word in {"-W", "-X"} else 1
    rest = args[index:]
    if rest[:1] == ["-c"]:
        return "read_only" if len(rest) > 1 and python_script_readonly(rest[1]) else None
    if heredoc is not None and (not rest or rest[:1] == ["-"]):
        # ``python - <<EOF`` / ``python <<EOF``: body must prove read-only.
        return "read_only" if python_script_readonly(heredoc) else None
    if rest[:2] == ["-m", "pip"]:
        # ``--log FILE`` writes wherever it appears; it must fail every form.
        if any(word.split("=", 1)[0] in {"-l", "--log", "--log-file"} for word in rest[2:]):
            return None
        sub = rest[2] if len(rest) > 2 else ""
        if sub == "freeze":
            return "read_only" if len(rest) == 3 else None
        return "remote" if sub in {"list", "show", "check", "inspect"} else None
    return None


_REMOTE_SUBCOMMANDS = {
    "docker": "ps images logs inspect info stats top port history version",
    "kubectl": "get describe logs top api-resources explain cluster-info version",
    "pm2": "list ls status jlist show describe logs info prettylist",
    "launchctl": "list print",
    "systemctl": "status is-active is-enabled list-units list-unit-files show cat",
    "brew": "list info config outdated search deps leaves",
    "go": "env list doc",
    "cargo": "tree metadata",
    "uv": "tree",
}
_REMOTE_GH_ACTIONS = {"view", "list", "diff", "checks", "status"}
_REMOTE_TOOLS = frozenset({
    "ssh", "scp", "sftp", "rsync", "mosh", "ftp", "telnet",
})
_REMOTE_PS = frozenset("""
pwdx lsof netstat ss fuser jobs iwconfig top htop iotop vmstat vm_stat iostat
free who w last users finger nvidia-smi sensors lsblk lsusb lspci lsmod uptime
blkid xcode-select wmic tasklist systeminfo driverquery getmac
""".split())
_REMOTE_MUTATE = frozenset({
    "add", "del", "delete", "set", "change", "replace", "flush", "up", "down",
    "enable", "disable", "start", "stop", "restart", "connect", "disconnect",
    "write", "remove", "create", "new", "modify", "edit", "import", "reload",
    "apply", "move", "on", "off", "load", "unload",
})


def _remote_sub_head(head: str, args: list[str]) -> _EffectClass | None:
    """Arg-checked remote reads for tools that also ship mutating forms."""
    if head == "sysctl":
        return "remote" if not any(w.startswith("-w") or w == "--write" for w in args) else None
    if head == "defaults":
        return "remote" if args[:1] in (["read"], ["find"], ["domains"], ["help"]) else None
    if head == "gsettings":
        return "remote" if args[:1] in (["get"], ["list-keys"], ["list-schemas"],
                                        ["list-recursively"], ["describe"], ["range"],
                                        ["list-children"], ["monitor"], ["writable"]) else None
    if head == "ip":
        return ("remote" if args[:1] in (["addr"], ["address"], ["link"], ["route"], ["neigh"],
                                         ["rule"], ["maddr"], ["mroute"], ["tunnel"], ["-s"], ["-statistics"])
                and not (_REMOTE_MUTATE & set(args[1:])) else None)
    if head == "ifconfig":
        return "remote" if len(args) <= 1 and not (_REMOTE_MUTATE & set(args)) else None
    if head == "route":
        return "remote" if not args or args[:1] in (["-n"], ["print"], ["get"], ["-e"], ["-ee"]) else None
    if head == "arp":
        return "remote" if not any(w in {"-d", "-s", "-f", "add", "del", "delete", "set"}
                                   for w in args) else None
    if head == "nmcli":
        return ("remote" if not (_REMOTE_MUTATE & set(args)) and
                {"show", "status", "list", "get", "monitor"} & set(args) else None)
    if head == "mount":
        return "remote" if not args or args == ["-l"] else None
    if head == "sc":
        return "remote" if args[:1] in (["query"], ["queryex"], ["qc"], ["getdescription"],
                                        ["getdisplayname"], ["getkeyname"], ["enumdepend"]) else None
    if head == "kill":
        return "remote" if args == ["-l"] or args[:1] == ["--list"] else None
    return None


_REMOTE_SUB_HEADS = frozenset({
    "sysctl", "defaults", "gsettings", "ip", "ifconfig", "route", "arp", "nmcli",
    "mount", "sc", "kill",
})


def _git_effect(args: list[str]) -> _EffectClass | None:
    """Git: ``_git`` read forms stay ``read_only``; network-facing forms are
    remote reads, and extra local read-only subcommands are listed."""
    index = 0
    while index < len(args) and args[index].startswith("-"):
        if args[index] in {"-C", "-c", "--git-dir", "--work-tree"} and index + 1 < len(args):
            index += 2
        elif args[index] in {"--no-pager", "-P", "--no-optional-locks"} or \
                args[index].startswith(("--git-dir=", "--work-tree=")):
            index += 1
        else:
            return None
    if index >= len(args):
        return None
    sub, rest = args[index], args[index + 1:]
    if sub == "ls-remote":
        return "remote"
    if sub == "fetch":
        # fetch updates FETCH_HEAD and remote-tracking refs: it changes local
        # git state, so it is a barrier, not a proven no-change call.
        return None
    if _git(args):
        return "read_only"
    if sub in {"rev-parse", "rev-list", "ls-files", "ls-tree", "for-each-ref", "name-rev",
               "describe", "shortlog", "blame", "var", "count-objects", "check-ignore",
               "whatchanged", "merge-base", "cat-file", "diff-index", "diff-tree",
               "diff-files", "list-objects", "check-ref-format", "symbolic-ref"}:
        return "read_only"
    if sub == "show-ref":
        return None if any(word.split("=", 1)[0] in {"-d", "--delete"} for word in rest) else "read_only"
    if sub == "tag":
        # list/show forms read; bare ``git tag`` lists; a bare positional
        # without a list flag creates a tag.
        if not rest:
            return "read_only"
        if any(word.split("=", 1)[0] in {"-d", "--delete", "-a", "--annotate", "-s",
                                         "--sign", "-f", "--force", "-m", "--message",
                                         "-e", "--edit", "-u", "--local-user"}
               for word in rest):
            return None
        if any(word.split("=", 1)[0] in {"-l", "--list", "--show"}
               or (word.startswith("-n") and word[2:].isdigit()) for word in rest):
            return "read_only"
        return None
    if sub == "remote":
        if not rest or rest == ["-v"] or rest[0] == "get-url":
            return "read_only"
        return "remote" if rest[0] == "show" else None
    if sub == "config":
        cidx = 0
        while cidx < len(rest) and rest[cidx].startswith("-"):
            if rest[cidx] in {"--file", "--type", "--default", "--blob", "--scope", "-f"} \
                    and cidx + 1 < len(rest):
                cidx += 2
            else:
                cidx += 1
        sub_args = rest[cidx:]
        if sub_args and sub_args[0] in {"set", "unset", "rename-section",
                                        "remove-section", "edit"}:
            return None
        if sub_args and sub_args[0] in {"get", "get-all", "get-regexp", "list"}:
            return "read_only"
        forbidden = {"--unset", "--unset-all", "--remove-section", "--rename-section",
                     "--add", "--replace-all", "-e", "--edit"}
        if any(word.split("=", 1)[0] in forbidden for word in rest):
            return None
        if any(word in {"--get", "--get-all", "--get-regexp", "--list", "-l"} for word in rest):
            return "read_only"
        return "read_only" if len(sub_args) == 1 else None
    if sub == "stash":
        # bare ``git stash`` pushes; only the read forms are safe.
        return "read_only" if rest[:1] in (["list"], ["show"]) else None
    if sub == "worktree":
        return "read_only" if rest[:1] == ["list"] else None
    if sub == "reflog":
        return "read_only" if not rest or rest[0] in {"show", "list"} else None
    if sub == "submodule":
        return "read_only" if not rest or rest[0] == "status" else None
    return None


def _gh_effect(args: list[str]) -> _EffectClass | None:
    """All provable ``gh`` reads are remote reads, never covered observations."""
    if _gh(args):
        return "remote"
    if not args:
        return None
    sub, rest = _scope_subcommand(args)
    if sub == "search":
        return "remote"
    if sub == "auth" and _scope_subcommand(rest)[0] in {"status", "token"}:
        return "remote"
    return None


def _wget_effect(args: list[str]) -> _EffectClass | None:
    writes = {"-O", "--output-document", "-P", "--directory-prefix", "-c", "--continue",
              "--save-headers", "--save-cookies", "--post-data", "--post-file", "--method",
              "--body-data", "--body-file", "-k", "--convert-links", "-p", "--page-requisites",
              "-r", "--recursive", "-m", "--mirror", "--delete-after"}
    return "remote" if not any(word.split("=", 1)[0] in writes for word in args) else None


def _adb_effect(args: list[str]) -> _EffectClass | None:
    """Device reads only; input, screencap to a file, pull/push and installs fail."""
    if not args:
        return None
    if args[0] in {"devices", "get-state", "get-serialno"}:
        return "remote"
    if args[0] != "shell" or len(args) < 3:
        return None
    inner = args[1].casefold()
    if inner in {"cat", "ls", "getprop", "dumpsys", "pm", "settings", "wm", "id",
                 "uname", "printenv", "date", "uptime", "df", "du", "mount", "netstat", "ps"}:
        if inner in {"pm", "settings"}:
            second = args[2].casefold() if len(args) > 2 else ""
            return "remote" if second in {"list", "get", "path", "dump"} else None
        if inner == "wm":
            return "remote" if args[2].casefold() in {"size", "density", "overscan"} else None
        return "remote"
    return None


def _tmux_effect(args: list[str]) -> _EffectClass | None:
    if not args:
        return None
    return ("remote" if args[0] in {"display-message", "list-sessions", "list-windows",
                                    "list-panes", "show-options", "show-option", "show-environment",
                                    "display-message", "capture-pane", "info", "list-clients",
                                    "list-commands", "list-keys"} else None)


def _npm_effect(program: str, args: list[str]) -> _EffectClass | None:
    sub, rest = _scope_subcommand(args)
    if sub in {"ls", "list", "ll", "la", "view", "info", "show", "v", "outdated",
               "root", "prefix", "help", "search", "explain", "why", "audit"}:
        return None if sub == "audit" and "fix" in rest else "remote"
    if sub == "config" and _scope_subcommand(rest)[0] in {"get", "list", "ls"}:
        return "remote"
    script = _scope_subcommand(rest)[0] if sub in {"run", "run-script"} else sub if program != "npm" else ""
    if script == "lint" and not settings.enabled("RQ1_P_A1_SPECSTORY_STATUS"):
        return None
    if script in {"lint", "typecheck", "type-check", "check", "tsc", "test"} or script.startswith("test") or script.endswith(":check"):
        script_args = _scope_subcommand(rest)[1] if sub in {"run", "run-script"} else rest
        return None if _scope_script_writes(script_args) else "check"
    return None


def _stage_effect(stage: list[str], heredoc: str | None, depth: int) -> _EffectClass | None:
    """One pipeline stage's provable effect, or ``None``."""
    words = stage
    while words and _ASSIGNMENT.match(words[0]):
        words = words[1:]
    if not words:
        return "none"
    while True:
        unwrapped = _split_wrapper(words)
        if unwrapped is None:
            return None
        if unwrapped and unwrapped[0] == "\x00sh-c":
            if len(unwrapped) != 2:
                return None
            return command_effect(unwrapped[1], _depth=depth + 1)
        if unwrapped and unwrapped[0] == "\x00pwsh":
            if len(unwrapped) != 2:
                return None
            return _powershell_effect(unwrapped[1])
        if unwrapped is words or unwrapped == words:
            break
        if not unwrapped:
            return None
        words = unwrapped
    if not words:
        return "none"
    keyword = words[0]
    if keyword in _KEYWORD_SKIP:
        return "none" if len(words) == 1 else None
    if keyword == "for":
        return "none" if len(words) >= 4 and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", words[1]) and words[2] == "in" else None
    if keyword in _KEYWORD_PREFIX:
        return _stage_effect(words[1:], heredoc, depth) if len(words) > 1 else "none"
    if keyword in _KEYWORD_CONDITION:
        return _stage_effect(words[1:], heredoc, depth) if len(words) > 1 else None
    head = keyword.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".exe")
    head_fold = head.casefold()
    if head_fold in _NONE_HEADS:
        return "none"
    if head_fold == "git":
        # Authoritative: ``_git`` also sits in ``_EFFECT_STREAMS`` and would
        # re-admit ``fetch`` (a .git-ref write) as read_only after the git
        # dispatcher deliberately kept it unproven.
        return _git_effect(words[1:])
    # Remote-capable heads dispatch first: they demote previously-proven forms
    # (``git fetch``, ``gh``) to remote reads, which never become observations.
    remote = _remote_stage_effect(head_fold, words[1:], heredoc)
    if remote is not None:
        return remote
    if head in _EFFECT_STREAMS and _EFFECT_STREAMS[head](words[1:]):
        return "read_only"
    if _PS_HEAD.match(head):
        return _powershell_stage(words, depth)
    if _check_command(words):
        return "check"
    return None


def _remote_stage_effect(head_fold: str, args: list[str], heredoc: str | None) -> _EffectClass | None:
    """Remote/process/broker reads and npm-family checks; ``None`` means this
    helper does not claim the command (the caller falls through to checks)."""
    if head_fold == "git":
        return _git_effect(args)
    if head_fold == "gh":
        return _gh_effect(args)
    if head_fold == "curl":
        return "remote" if _scope_curl(args) else None
    if head_fold == "wget":
        return _wget_effect(args)
    if head_fold == "adb":
        return _adb_effect(args)
    if head_fold == "tmux":
        return _tmux_effect(args)
    if head_fold in _REMOTE_TOOLS:
        return None
    if head_fold in _REMOTE_PS:
        return "remote"
    if head_fold in _REMOTE_SUB_HEADS:
        return _remote_sub_head(head_fold, args)
    if re.fullmatch(r"python[\d.]*", head_fold):
        return _python_stage_effect(args, heredoc)
    if head_fold == "node":
        return "read_only" if args[:1] in (["--check"], ["-c"]) else None
    if head_fold in {"pip", "pip3", "pipx"}:
        sub = _scope_subcommand(args)[0]
        return "remote" if sub in {"list", "show", "freeze", "check", "inspect", "index"} else None
    if head_fold in {"npm", "pnpm", "yarn", "bun"}:
        return _npm_effect(head_fold, args)
    if head_fold == "uv" and args[:1] == ["pip"]:
        sub = _scope_subcommand(args[1:])[0]
        return "remote" if sub in {"list", "show", "freeze", "check", "tree"} else None
    if head_fold == "docker" and args[:1] == ["compose"]:
        sub = _scope_subcommand(args[1:])[0]
        return "remote" if sub in {"ps", "logs", "config", "ls", "images", "top", "version"} else None
    if head_fold == "flutter":
        sub = _scope_subcommand(args)[0]
        if sub in {"devices", "emulators", "doctor"}:
            return "remote"
        return "check" if sub in {"analyze", "test"} else None
    if head_fold in _REMOTE_SUBCOMMANDS:
        sub = _scope_subcommand(args)[0]
        return "remote" if sub in _REMOTE_SUBCOMMANDS[head_fold].split() else None
    if head_fold in {"entire", "bd", "workmux"}:
        sub, rest = _scope_subcommand(args)
        if _SCOPE_INFO & set(args):
            return "remote"
        if sub in {"status", "list", "ls", "show", "view", "info", "diff", "log"}:
            return "remote"
        if head_fold != "workmux" and sub in {"session", "trail", "agent", "checkpoints", "checkpoint"} \
                and rest[:1] in (["list"], ["ls"], ["show"], ["info"], ["view"], ["status"], ["finding"], ["help"]):
            return "remote"
        return None
    return None


_PS_HEAD = re.compile(r"^[A-Za-z][A-Za-z0-9]*-[A-Za-z][A-Za-z0-9]+$")
_PS_READ = frozenset("""
get-content get-childitem get-item get-itemproperty get-itempropertyvalue test-path
resolve-path split-path join-path select-object select-string where-object foreach-object
measure-object sort-object format-table format-list format-wide format-custom format-hex
out-string convertto-json convertto-csv convertto-xml convertto-html convertto-string
convertfrom-json convertfrom-csv convertfrom-stringdata group-object compare-object
get-member get-unique get-filehash get-location get-history get-variable get-help
write-output get-command get-acl get-executionpolicy get-timezone get-culture get-uiculture
get-psdrive get-psprovider get-module import-csv get-host out-null get-date get-random
""".split())
_PS_REMOTE = frozenset("""
get-process get-service get-ciminstance get-wmiobject get-netadapter get-netipaddress
test-connection test-netconnection resolve-dnsname get-job receive-job wait-job get-event
get-winevent get-eventlog get-computerinfo get-hotfix get-scheduledtask get-localuser
invoke-webrequest invoke-restmethod wait-process get-psbreakpoint get-runspace
get-dscresource get-pscallstack get-error new-guid measure-command
""".split())
_PS_NONE = frozenset("""
start-sleep set-location push-location pop-location clear-host write-verbose write-debug
write-warning write-information write-error out-null new-alias set-alias get-alias
""".split())
_PS_FAIL_VERBS = re.compile(
    r"(?i)^(set|new|remove|add|clear|copy|move|rename|stop|start(?!-sleep)|restart|"
    r"invoke|iex|out-file|tee-object|export|import-module|register|unregister|send|"
    r"enter|exit|use|install|uninstall|publish|expand|compress|repair|restart|suspend|"
    r"resume|limit|mount|dismount|backup|restore|checkpoint|undo|redo|complete|confirm|"
    r"deny|grant|block|unblock|protect|unprotect|lock|unlock|open|close|hide|watch|debug|"
    r"trace|show|wait|receive|update|find|save|sync|split|join|read|write|enable|disable|"
    r"approve|step)-", )
_PS_ALIAS = {
    "gc": "get-content", "cat": "get-content", "type": "get-content", "gci": "get-childitem",
    "ls": "get-childitem", "dir": "get-childitem", "gi": "get-item", "gcm": "get-command",
    "sls": "select-string", "select": "select-object", "where": "where-object", "?": "where-object",
    "foreach": "foreach-object", "%": "foreach-object", "sort": "sort-object",
    "measure": "measure-object", "group": "group-object", "compare": "compare-object",
    "sleep": "start-sleep", "echo": "write-output", "write": "write-output",
    "cd": "set-location", "pwd": "get-location", "gl": "get-location", "ps": "get-process",
    "gps": "get-process", "gcim": "get-ciminstance", "iwr": "invoke-webrequest",
    "irm": "invoke-restmethod", "curl": "invoke-webrequest", "wget": "invoke-webrequest",
    "gdr": "get-psdrive", "oh": "out-host", "ft": "format-table", "fl": "format-list",
    "fc": "format-custom", "gcm ": "get-command", "sasv": "start-sleep", "cls": "clear-host",
    "clear": "clear-host", "history": "get-history", "h": "get-history", "r": "invoke-history",
    "cd..": "set-location", "pushd": "push-location", "popd": "pop-location",
}
_PS_FAIL_ALIAS = frozenset({
    "rm", "del", "rd", "rmdir", "erase", "cp", "copy", "cpi", "mv", "move", "mi", "ren",
    "rni", "md", "mkdir", "ni", "sc", "set-content", "ac", "add-content", "clc", "sp",
    "kill", "stop-process", "spsv", "start", "saps", "iex", "icm", "wjb", "sajb",
    "set", "sv", "new", "mount", "ndr", "rv", "sn",
})
_PS_NET_WRITE = re.compile(r"(?i)\[.*\]::(write|set|create|delete|move|copy|append|replace|kill|stop|start|remove)")
_PS_NET_READ = re.compile(
    r"(?i)\[[\w.]+\]::(read|get|exists|enumerate|openread|match|ismatch|escape|unescape|"
    r"isnullorempty|isnullorwhitespace|join|concat|format|parse|tryparse|compare|"
    r"todatetime|topath|getfiles|getdirectories|getfilename|getextension|combine|"
    r"getfullpath|getdirectoryname|getfileattributes|readalltext|readalllines|readallbytes)\w*\s*\(")


def _ps_known_head(head_fold: str) -> str | None:
    if head_fold in _PS_READ or head_fold in _PS_REMOTE or head_fold in _PS_NONE:
        return head_fold
    return _PS_ALIAS.get(head_fold)


def _powershell_stage(words: list[str], depth: int) -> _EffectClass | None:
    """One PowerShell stage; words were split at top level by the PS segmenter."""
    if not words:
        return None
    # Same normalization as _stage_effect: without it a path-suffixed
    # Verb-Noun (``C:\tools\Get-Foo.exe``) would bounce between the two
    # dispatchers forever.
    head = words[0].replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".exe")
    joined = " ".join(words)
    if head.startswith("$"):
        return None
    if head.startswith("["):
        if _PS_NET_WRITE.search(joined):
            return None
        if _PS_NET_READ.search(joined):
            return "read_only"
        return None if "::" in joined else "none"
    resolved = _PS_ALIAS.get(head.casefold(), head)
    fold = resolved.casefold()
    if fold in _PS_FAIL_ALIAS:
        return None
    if fold in _PS_READ:
        if fold in {"foreach-object", "where-object"}:
            inner = _ps_scriptblock(joined[joined.find("{"):] if "{" in joined else "")
            if inner is not None:
                inner_effect = _powershell_effect(inner, depth + 1)
                if inner_effect is None:
                    return None
                return "read_only" if inner_effect in {"read_only", "none"} else inner_effect
        if fold == "out-null":
            return "none"
        return "read_only"
    if fold in _PS_REMOTE:
        if fold in {"invoke-webrequest", "invoke-restmethod"}:
            # ``curl``/``wget``/``iwr``/``irm`` alias here, so both dialects
            # appear: PowerShell ``-Method``/``-OutFile`` and POSIX ``-d``,
            # ``-X``, ``-o``. Anything that sends data or writes a file is
            # not a proven no-change read.
            if _ps_web_writes(words[1:]):
                return None
        return "remote"
    if fold in _PS_NONE:
        return "none"
    if _PS_FAIL_VERBS.match(fold):
        return None
    if _PS_HEAD.match(head):
        return None
    return _stage_effect(words, None, depth)


def _ps_web_writes(words: list[str]) -> bool:
    """Whether Invoke-WebRequest-family args (either dialect) send data or
    write a file. Read flags (``-H``, ``-A``, ``-m``, ``-k``, ``-s`` …) pass."""
    index = 0
    while index < len(words):
        key, _, value = words[index].partition("=")
        fold = key.casefold()
        if fold in {"-d", "--data", "--data-raw", "--data-binary", "--data-ascii",
                    "--data-urlencode", "--json", "-f", "--form", "--form-string",
                    "-t", "--upload-file", "-k", "--config", "-o", "--output",
                    "--output-document", "--output-file", "-O".casefold(),
                    "--remote-name", "--post-data", "--post-file", "--body-data",
                    "--body-file", "--save-headers", "--save-cookies", "-p",
                    "--directory-prefix", "-c", "--continue", "-p",
                    "--page-requisites", "-r", "--recursive", "--mirror",
                    "--delete-after", "-outfile", "-infile", "-body", "-form",
                    "-multipartformdatacontent"}:
            return True
        if fold in {"-x", "--request", "-method", "--method"}:
            if not value and index + 1 < len(words):
                index += 1
                value = words[index]
            if value.casefold().strip("\"'") not in {"get", "head", "options", "trace"}:
                return True
        index += 1
    return False


def _ps_scriptblock(text: str) -> str | None:
    """The ``{ ... }`` body of a ForEach/if stage, or ``None`` when absent."""
    text = text.strip()
    if not (text.startswith("{") and text.endswith("}")):
        return None
    return text[1:-1]


def _powershell_effect(command: str, depth: int = 0) -> _EffectClass | None:
    """Effect of a PowerShell command line; every statement must be provable."""
    if depth > _SUBST_DEPTH:
        return None
    stages = _ps_stages(command)
    if stages is None or not stages:
        return None
    found: set[str] = set()
    for words in stages:
        if not words:
            return None
        joined = " ".join(words)
        if words[0].startswith("$"):
            match = re.match(r"(?is)^\$\w+\s*[-+*/%]?=\s*(?!=)\s*(.+)$", joined)
            if match is None:
                if re.match(r"(?i)^\$env:\w+\s*=", joined):
                    found.add("none")
                    continue
                if re.match(r"(?i)^\$\w+(\.\w+)*\s*=", joined):
                    return None
                if _PS_NET_WRITE.search(joined) or re.search(r"(?i)::(new|invoke)\s*\(", joined):
                    return None
                found.add("none")
                continue
            rhs = match.group(1)
            if _PS_NET_WRITE.search(rhs):
                return None
            inner = _ps_stages(rhs)
            if inner is None or len(inner) != 1:
                return None
            first = inner[0][0] if inner[0] else ""
            if not (first.startswith("[") or _ps_known_head(first.casefold())
                    or _PS_HEAD.match(first) or _PS_FAIL_VERBS.match(first)):
                # RHS is a literal/expression, not a command: no state change.
                found.add("none")
                continue
            effect = _powershell_stage(inner[0], depth)
            if effect is None:
                return None
            found.add(effect)
            continue
        control = re.match(
            r"(?is)^(if|elseif|else|foreach|for|while|switch)\s*(\([^)]*\))?\s*\{(.*)\}\s*$",
            joined)
        if control:
            clause, condition, body = control.groups()
            if condition and _PS_NET_WRITE.search(condition):
                return None
            effect = _powershell_effect(body or "", depth + 1)
            if effect is None:
                return None
            found.add(effect)
            continue
        if re.match(r"(?i)^(try|catch|finally)\s*\{", joined):
            return None
        effect = _powershell_stage(words, depth)
        if effect is None:
            return None
        found.add(effect)
    if not found:
        return "none"
    return "check" if "check" in found else "remote" if "remote" in found else (
        "read_only" if "read_only" in found else "none")


def _ps_stages(command: str) -> list[list[str]] | None:
    """Split on ``;``/``&&``/``||``/``|``/``&``/newlines outside quotes and
    ``{}``/``()`` nesting; braces stay inside their stage text."""
    stages: list[list[str]] = [[]]
    current: list[str] = []
    quote: str | None = None
    brace = paren = 0
    index = 0
    text = command

    def flush_word() -> None:
        nonlocal current
        if current:
            stages[-1].append("".join(current))
            current = []

    def flush_stage() -> None:
        flush_word()
        if stages[-1]:
            stages.append([])

    while index < len(text):
        char = text[index]
        if char == "\\" and quote != "'":
            current.append(text[index:index + 2])
            index += 2
            continue
        if quote is not None:
            if char == quote:
                quote = None
            else:
                current.append(char)
            index += 1
            continue
        if char in "'\"":
            quote = char
            index += 1
            continue
        if char == "#":
            while index < len(text) and text[index] != "\n":
                index += 1
            continue
        if char in "{(":
            brace += char == "{"
            paren += char == "("
            current.append(char)
        elif char in "})":
            brace -= char == "}"
            paren -= char == "("
            if brace < 0 or paren < 0:
                return None
            current.append(char)
        elif brace == 0 and paren == 0 and char in ";&|\n":
            if char == "&" and index + 1 < len(text) and text[index + 1] == "&":
                flush_stage()
                index += 1
            elif char == "|" and index + 1 < len(text) and text[index + 1] == "|":
                flush_stage()
                index += 1
            else:
                flush_stage()
        elif brace == 0 and paren == 0 and char in "><":
            if char == ">":
                return None  # any PS redirection writes a file
            return None
        elif char.isspace():
            flush_word()
        else:
            current.append(char)
        index += 1
    if quote is not None or brace or paren:
        return None
    flush_word()
    return [stage for stage in stages if stage] or None


_POWERSHELL_MARK = re.compile(
    r"(?i)\b(?:get|set|new|remove|select|where|foreach|measure|sort|format|out|test|"
    r"resolve|compare|group|convertto|convertfrom|start|stop|invoke|add|clear|copy|"
    r"move|rename|tee|import|export|join|split|wait|receive|find|save|install|update|"
    r"push|pop|enable|disable|register|unregister|show|hide|watch|debug|trace|limit|"
    r"mount|dismount|backup|checkpoint|undo|redo|complete|confirm|deny|grant|block|"
    r"unblock|protect|unprotect|lock|unlock|open|close|read|write|send|enter|exit|"
    r"use|repair|restart|suspend|resume|publish|expand|compress|approve|step)-[a-z]"
    r"|\$env:|\$_\b|foreach \(|pwsh\b|powershell\b")


def _looks_powershell(command: str) -> bool:
    return bool(_POWERSHELL_MARK.search(command))


def command_effect(command: str | None, *, _depth: int = 0) -> Literal["read_only", "remote", "check"] | None:
    """Provable effect of a shell command for the evidence path.

    ``read_only`` = a local read (can be an observation), ``remote`` = provably
    no local state change but never a stable observation (remote reads, process
    or task state, waits, bookkeeping), ``check`` = a test/lint run.  ``None``
    keeps the command unknown.  Segments are only proven when every one of them
    is; a mixed write/read command is never classified.
    """
    if not isinstance(command, str) or not command.strip() or _depth > _SUBST_DEPTH:
        return None
    extracted = _extract_heredocs(command)
    if extracted is None:
        return None
    skeleton, bodies = extracted
    for marker, body in bodies.items():
        if marker.endswith("!q"):
            continue
        if bodies.get(marker + "!q") == "":
            inner = _substitute_readonly(body, _depth)
            if inner is None:
                return None
    text = _substitute_readonly(skeleton, _depth)
    if text is None:
        return None
    segments = _effect_segments(without_stderr_redirects(text).strip(), bodies)
    if segments is None:
        if _looks_powershell(command):
            result = _powershell_effect(command)
            return None if result in {None, "none"} else result
        return None
    found: set[str] = set()
    for segment in segments:
        for stage in segment:
            if stage["wrote"]:
                return None
            effect = _stage_effect(stage["words"], stage["heredoc"], _depth)
            if effect is None:
                return None
            found.add(effect)
    if "check" in found:
        return "check"
    if "remote" in found:
        return "remote"
    if "read_only" in found:
        return "read_only"
    return "remote"  # proven no-change with nothing to observe (cd, sleep, export)


def _evidence_command_class(command: str | None) -> CommandClass | None:
    """``read_only``, ``check``, or ``None`` for anything else.

    Allowed: optional ``cd DIR &&`` segments, then ``&&``-joined segments
    whose first command is listed and whose pipe stages are listed filters.
    Kept deliberately narrower than :func:`command_effect`: the coverage
    observation side of the evidence pair is only trusted with this table.
    """
    if not isinstance(command, str) or not command.strip():
        return None
    segments = _segments(command, sequences=True)
    if segments is None and '$(git rev-parse --git-common-dir)' in command:
        # This literal query returns a directory and has no write effect.
        # Substitute only for effect classification, never for path identity
        # or read coverage. All other expansions and effects still fail below.
        effect_form = command.replace('$(git rev-parse --git-common-dir)', '__git_directory_query__')
        segments = _segments(effect_form, sequences=True)
    if segments is None:
        return None
    found: set[str] = set()
    for segment_index, segment in enumerate(segments):
        first, filters = _unwrapped(segment[0]), segment[1:]
        if not first:
            return None
        if len(segment) == 1 and _is_cd(first):
            continue
        if len(segment) == 1 and (first[0] == "export" and len(first) > 1
                and all(re.match(r"^[A-Za-z_][A-Za-z_0-9]*=", word) for word in first[1:])
                or segment_index < len(segments) - 1 and first[0] == "sleep" and len(first) == 2
                and re.fullmatch(r"\d+(?:\.\d+)?", first[1])):
            continue
        if "=" in first[0]:
            return None
        head = first[0].replace("\\", "/").rsplit("/", 1)[-1]
        if head in _READ_ONLY and _READ_ONLY[head](first[1:]):
            found.add("read_only")
        elif head in {"python", "python3"} and first[1:] == ["-m", "pip", "freeze"]:
            # Listing installed versions is an observation; arbitrary pip
            # options (including --log) and other Python programs are not.
            found.add("read_only")
        elif head.casefold() in _POWERSHELL_READ_ONLY:
            found.add("read_only")
        elif _check_command(first):
            found.add("check")
        else:
            return None
        for stage in filters:
            name = stage[0]
            if name not in _PIPE_FILTERS or not _PIPE_FILTERS[name](stage[1:]):
                return None
    if not found:
        return None
    return "check" if "check" in found else "read_only"


def readonly_xargs_script(command: str | None) -> bool:
    """Prove the literal positional file-reader loop, without evaluating shell text."""
    if not isinstance(command, str):
        return False
    match = re.fullmatch(r"(.*?)\|\s*xargs\s+-n\s*1\s+(?:sh|bash)\s+-c\s+'([^']*)'\s*", command, re.DOTALL)
    if match is None or _evidence_command_class(match[1]) != "read_only":
        return False
    # Single quoting above makes the script literal. Positional parameters are
    # data arguments only; executable names, substitutions and effects stay unknown.
    segments = _segments(match[2], sequences=True)
    if not segments:
        return False
    for pipeline in segments:
        for words in pipeline:
            if not words or words[0] not in {"printf", "head", "tail", "cat"}:
                return False
            args = words[1:]
            if any(re.search(r"\$(?![0-9](?:\D|$))", arg) for arg in args):
                return False
            if words[0] == "printf":
                if not args or args[0].startswith("-"):
                    return False
            elif not _READ_ONLY[words[0]](args):
                return False
    return True


def windows_check_command(command: str | None) -> bool:
    """Preserve an explicit Windows executable path before POSIX tokenization.

    Only the executable word is normalized; arguments and command identity stay
    untouched, and the existing check classifier rejects writing options.
    """
    if not isinstance(command, str):
        return False
    match = re.match(r'\s*("[^"\r\n]+\\[^"\r\n]+"|[^\s";&|<>]+\\[^\s";&|<>]+)(?=\s|$)', command)
    if match is None:
        return False
    executable = match[1].strip('"').replace("\\", "/")
    normalized = '"' + executable + '"' + command[match.end():]
    return _evidence_command_class(normalized) == "check"


# ---------------------------------------------------------------------------
# fix1126-d (attr-pri2 P2-7): remote ssh commands
# ---------------------------------------------------------------------------

_SSH_OPTIONS_WITH_VALUE = frozenset({
    "-p", "-i", "-o", "-l", "-F", "-J", "-L", "-R", "-D", "-b", "-c", "-E",
    "-e", "-I", "-m", "-O", "-Q", "-S", "-W", "-w",
})
_REMOTE_HOME = "/__remote_home__"


def ssh_remote_command(command: str | None) -> tuple[str, str] | None:
    """``ssh [options] host '<remote command>'`` → ``(host, remote command)``.

    The remote command is tokenized by the same shell lexer; ``~/`` inside it
    is rewritten to an absolute marker so the local read parser accepts it.
    The path identity carries the host (see :func:`remote_scoped_path`), so a
    remote path never collides with a local file of the same name.
    """
    if not isinstance(command, str):
        return None
    match = re.match(r"^\s*ssh\s+(?P<rest>.+)$", command, re.S)
    if match is None:
        return None
    tokens = _tokenize_command(match.group("rest"))
    if tokens is None or any(operator for _, operator in tokens):
        return None
    words = [value for value, _ in tokens]
    index = 0
    while index < len(words):
        word = words[index]
        if word in _SSH_OPTIONS_WITH_VALUE:
            index += 2
            continue
        if word.startswith("-"):
            index += 1
            continue
        break
    if index >= len(words) - 1:
        return None
    host = words[index]
    if not host or host.startswith("-"):
        return None
    body = " ".join(words[index + 1:])
    if not body.strip():
        return None
    body = re.sub(r"(?<![\w.])~/", _REMOTE_HOME + "/", body)
    return host, body


def remote_scoped_path(host: str, path: str) -> str:
    """The identity of a remote path: host-scoped, absolute, slash-normalized."""
    text = str(path).replace("\\", "/")
    if text == "~":
        text = _REMOTE_HOME
    elif text.startswith("~/"):
        text = _REMOTE_HOME + text[1:]
    return "/__remote__/" + host + "/" + text.lstrip("/")
