"""Which shell commands only read files in a fixed form, and what they prove.

This is the "may this earlier read be reused" question: parse_shell_read names
the files and line ranges a command printed, and numbered_output_range proves
the printed line numbers.  The shared command whitelist lives in shell_words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.engine import settings

from src.engine.semantics.shell_words import (
    CommandClass,
    _CHECK_HEADS,
    _CHECK_LAUNCHERS,
    _FIND_PRIMARIES,
    _FIND_PRIMARIES_WITH_VALUE,
    _FIXING_OPTIONS,
    _GH_READ,
    _GIT_COMMON,
    _GIT_FLAGS,
    _GIT_SHORT,
    _GIT_VALUE,
    _GREP_VALUE,
    _NUMBER,
    _P_GIT_REV_PARSE_FLAGS,
    _PIPE_FILTERS,
    _P_LINT_HEADS,
    _READ_ONLY,
    _RG_VALUE,
    _SED_PRINT,
    _ShellToken,
    _STDERR_REDIRECT,
    _WRAPPERS,
    _any_args,
    _check_command,
    _cut,
    _date,
    _file,
    _find,
    _git,
    _grep,
    _gh,
    _head_tail,
    _head_tail_first,
    _is_cd,
    _jq,
    _ls,
    _nl,
    _options_ok,
    _plain_files,
    _ps,
    _pwd,
    _rg,
    _sed_print,
    _segments,
    _short_flags,
    _sort,
    _stat,
    _tokenize_command,
    _tree,
    _uniq,
    _unwrapped,
    _wc,
    _which,
    classify_command,
    remote_scoped_path,
    ssh_remote_command,
    without_stderr_redirects,
)

@dataclass(frozen=True)
class ShellReadTarget:
    path: str
    """As written, joined onto a leading ``cd`` directory when relative."""
    start: int | None
    end: int | None
    """1-based inclusive lines; ``end=None`` with ``start=1`` is the whole
    file. ``start=None`` (``tail``) is a read whose lines are unknown."""


@dataclass(frozen=True)
class ShellRead:
    targets: tuple[ShellReadTarget, ...]
    numbered: bool
    """``nl -ba F | sed -n 'a,bp'``: success is proven by the printed line
    numbers, not the pipeline's exit code."""


_SED_RANGE = re.compile(r"^(\d+),(\d+)p$")
_UNSAFE_PATH = re.compile(r"[*?\[\]~$]")
_AWK_CONDITION = re.compile(r"^NR(==|>=|<=|>|<)(\d+)$")
_AWK_PRINT_ARG = re.compile(r"^(?:NR|\$0|NF)$")
# An action that carries any of these could write somewhere else than stdout.
_AWK_UNSAFE_ACTION = re.compile(r"[>|;`]|system\s*\(|getline")


def _count(word: str) -> int | None:
    return int(word) if _NUMBER.match(word) and int(word) > 0 else None


def _plain_path(word: str) -> str | None:
    return None if not word or word.startswith("-") or _UNSAFE_PATH.search(word) else word


def _awk_condition_window(condition: str) -> tuple[int | None, int | None] | None:
    """The lines an ``NR`` condition selects, or ``None`` when any clause is
    not an ``NR``-number comparison.  ``&&``-joined clauses intersect and a
    binary ``cond,cond`` clause is an awk range: it turns on at the first
    condition and off after the second."""
    lowers: list[int] = []
    uppers: list[int] = []
    for clause in condition.split("&&"):
        parts = [part.strip() for part in clause.split(",")]
        if len(parts) > 2:
            return None
        if len(parts) == 2:
            first = _AWK_CONDITION.match(parts[0])
            second = _AWK_CONDITION.match(parts[1])
            if (first is None or second is None
                    or first.group(1) not in {"==", ">=", ">"}
                    or second.group(1) not in {"==", "<=", "<"}):
                return None
            lowers.append(int(first.group(2)) + (1 if first.group(1) == ">" else 0))
            uppers.append(int(second.group(2)) - (1 if second.group(1) == "<" else 0))
            continue
        match = _AWK_CONDITION.match(parts[0])
        if match is None:
            return None
        operator, number = match.group(1), int(match.group(2))
        if operator == "==":
            lowers.append(number)
            uppers.append(number)
        elif operator == ">=":
            lowers.append(number)
        elif operator == ">":
            lowers.append(number + 1)
        elif operator == "<=":
            uppers.append(number)
        else:
            uppers.append(number - 1)
    start = max(lowers) if lowers else 1
    end = min(uppers) if uppers else None
    return None if end is not None and start > end else (start, end)


def _awk_print_range(program: str) -> tuple[int, int | None] | None:
    """The lines one print-only awk program shows: ``(1, None)`` the whole file,
    ``(a, b)`` a ``NR`` window, ``None`` when the form is not trusted.

    An action that prints cannot change the file, but it can still write
    elsewhere: a redirect, a pipe, ``system``, ``getline``, or a second
    statement all stay unrecognized.  With an ``NR`` window condition any
    print expression is trusted — ``{print $2, NR, $0}`` still only shows the
    window's lines; without one only the proven-safe print arguments
    (``NR``/``$0``/``NF``) are."""
    text = program.strip()
    condition, action = text, None
    if "{" in text:
        before, _, after = text.partition("{")
        block, close, tail = after.partition("}")
        if not close or tail.strip():
            return None
        condition, action = before.strip(), block.strip()
        if not action:
            return None
        if _AWK_UNSAFE_ACTION.search(action):
            return None
        if action.split()[0] not in {"print", "printf"}:
            return None
    start: int | None = 1
    end: int | None = None
    windowed = False
    if condition:
        found = _awk_condition_window(condition)
        if found is None:
            return None
        start, end = found
        windowed = True
    if action is not None and not windowed:
        words = action.split()
        if words[0] == "print":
            args = action[len("print"):].strip()
            if args and any(not _AWK_PRINT_ARG.match(item.strip())
                            for item in args.split(",")):
                return None
        else:
            rest = action[len("printf"):].strip()
            if not rest.startswith('"'):
                return None
            close_quote = rest.find('"', 1)
            if close_quote == -1:
                return None
            args = rest[close_quote + 1:].strip()
            if args and not args.startswith(","):
                return None
            args = args[1:].strip() if args else ""
            if args and any(not _AWK_PRINT_ARG.match(item.strip())
                            for item in args.split(",")):
                return None
    return start, end


def _awk_read(args: list[str]) -> ShellReadTarget | None:
    """One ``awk`` invocation that only prints from a single file.

    Only an attached ``-F<value>`` separator flag is accepted; ``-f``, ``-v``,
    ``-i inplace`` and every other flag keeps the invocation unrecognized."""
    rest = list(args)
    while rest and len(rest[0]) > 2 and rest[0].startswith("-F"):
        rest = rest[1:]
    if len(rest) != 2:
        return None
    program, path = rest
    if _plain_path(path) is None:
        return None
    found = _awk_print_range(program)
    if found is None:
        return None
    start, end = found
    return ShellReadTarget(path, start, end)


def _nl_all_lines(args: list[str]) -> bool:
    """``-b a`` numbers blank lines too, so the gutter is a full-line proof."""
    for index, word in enumerate(args):
        if word == "--body-numbering=a":
            return True
        if word == "-b" and index + 1 < len(args):
            return args[index + 1] == "a"
        if word.startswith("-b") and len(word) > 2 and word[1] != "-":
            return word[2:] == "a"
    return False


def _read_stage(words: list[str]) -> list[ShellReadTarget] | None:
    head, args = words[0], words[1:]
    if head == "cat":
        paths = [_plain_path(word) for word in args]
        if not paths or None in paths:
            return None
        return [ShellReadTarget(path, 1, None) for path in paths]  # type: ignore[arg-type]
    if head == "awk":
        found = _awk_read(args)
        return None if found is None else [found]
    if head == "nl":
        if not _nl(args):
            return None
        paths = []
        index = 0
        while index < len(args):
            word = args[index]
            if word in {"-b", "-w", "-s"}:
                index += 2
                continue
            if (word.startswith("-") and len(word) > 2 and word[1] != "-"
                    and word[:2] in {"-b", "-w", "-s"}):
                index += 1
                continue
            if word.startswith("-"):
                return None
            paths.append(word)
            index += 1
        if len(paths) != 1:
            return None
        path = _plain_path(paths[0])
        return [ShellReadTarget(path, 1, None)] if path is not None else None
    if head in {"head", "tail"}:
        count: int | None = None
        rest = args
        if len(args) == 3 and args[0] == "-n":
            count, rest = _count(args[1]), args[2:]
        elif len(args) == 2 and re.match(r"^-n?\d+$", args[0]):
            count, rest = _count(args[0].lstrip("-n")), args[1:]
        path = _plain_path(rest[0]) if len(rest) == 1 else None
        if count is None or path is None:
            return None
        return [ShellReadTarget(path, 1, count) if head == "head"
                else ShellReadTarget(path, None, None)]
    if head == "sed" and len(args) == 3 and args[0] == "-n":
        match = _SED_RANGE.match(args[1])
        path = _plain_path(args[2])
        if match is None or path is None:
            return None
        start, end = int(match.group(1)), int(match.group(2))
        return [ShellReadTarget(path, start, end)] if 1 <= start <= end else None
    if head.casefold() == "get-content":
        found = _get_content_read(args)
        return None if found is None else [found]
    return None


def _get_content_read(args: list[str]) -> ShellReadTarget | None:
    """One ``Get-Content`` file read, windowed by its own flags.

    ``-TotalCount``/``-Head``/``-First N`` show the first N lines;
    ``-Tail N`` shows a tail whose position is not knowable statically —
    ``(None, None)`` marks that unbounded tail like ``tail`` does.  Any other
    flag (``-Wait``, ``-Delimiter``, ``-Filter``…) keeps it unrecognized."""
    path: str | None = None
    end: int | None = None
    tail = False
    index = 0
    while index < len(args):
        arg = args[index]
        low = arg.casefold()
        if low == "-raw":
            index += 1
            continue
        if low in {"-totalcount", "-head", "-first"}:
            if index + 1 >= len(args):
                return None
            count = _count(args[index + 1])
            if count is None:
                return None
            end = count if end is None else min(end, count)
            index += 2
            continue
        if low == "-tail":
            if index + 1 >= len(args) or _count(args[index + 1]) is None:
                return None
            tail = True
            index += 2
            continue
        if low in {"-path", "-literalpath"}:
            if index + 1 >= len(args):
                return None
            candidate = args[index + 1]
            if path is not None or _plain_path(candidate) is None:
                return None
            path = candidate
            index += 2
            continue
        if arg.startswith("-") or path is not None or _plain_path(arg) is None:
            return None
        path = arg
        index += 1
    if path is None:
        return None
    if tail:
        return ShellReadTarget(path, None, None)
    return ShellReadTarget(path, 1, end)


def _select_window(stage: list[str], target: ShellReadTarget) -> ShellReadTarget | None:
    """A ``Select-Object`` stage's window transform of the previous read.

    ``-Skip N`` moves the start N lines down, ``-First``/``-Head N`` keeps the
    next N, ``-Index i`` keeps the single 0-based line, and ``-Last``/
    ``-Tail``/``-SkipLast`` produce a tail whose position is unknown.  Any
    other parameter keeps the stage unrecognized."""
    args = stage[1:]
    skip = 0
    first: int | None = None
    index_single: int | None = None
    tail = False
    index = 0
    while index < len(args):
        low = args[index].casefold()
        if low in {"-first", "-head"}:
            if index + 1 >= len(args):
                return None
            first = _count(args[index + 1])
            if first is None:
                return None
        elif low in {"-last", "-tail", "-skiplast"}:
            if index + 1 >= len(args) or _count(args[index + 1]) is None:
                return None
            tail = True
        elif low == "-skip":
            if index + 1 >= len(args) or not _NUMBER.match(args[index + 1]):
                return None
            skip = int(args[index + 1])
        elif low == "-index":
            if index + 1 >= len(args) or not re.fullmatch(r"-?\d+", args[index + 1]):
                return None
            index_single = int(args[index + 1])
        else:
            return None
        index += 2
    if index_single is not None:
        if len(args) != 2 or index_single < 0 or target.start is None:
            return None
        line = target.start + index_single
        if target.end is not None and line > target.end:
            return None
        return ShellReadTarget(target.path, line, line)
    start = target.start + skip if target.start is not None else None
    if tail:
        return ShellReadTarget(target.path, None, None)
    end = target.end
    if first is not None and start is not None:
        top = start + first - 1
        end = top if end is None else min(end, top)
    if start is not None and end is not None and start > end:
        return None
    return ShellReadTarget(target.path, start, end)


def _read_pipeline(segment: list[list[str]]) -> list[ShellReadTarget] | None:
    first = _unwrapped(segment[0])
    found = _read_stage(first) if first else None
    if found is None or len(found) != 1:
        return None
    if found[0].start is None:
        # fix1126-d: ``tail -n A FILE | tail -n B`` is still a tail read of
        # FILE (last B lines); the printed position stays unknown, but the
        # bound is read from the command by command_view.
        target = found[0]
        for stage in segment[1:]:
            if not stage or stage[0] != "tail":
                return None
            tail_stage = _read_stage(stage + [target.path])
            if tail_stage is None or len(tail_stage) != 1 or tail_stage[0].start is not None:
                return None
            target = tail_stage[0]
        return [target]
    target = found[0]
    for stage in segment[1:]:
        # Removing ANSI colour escapes preserves line identities and counts.
        if stage == ["sed", r"s/\x1b\[[0-9;]*m//g"]:
            continue
        if stage and stage[0].casefold() in {"select-object", "select"}:
            selected = _select_window(stage, target)
            if selected is None:
                return None
            target = selected
            continue
        if not stage or stage[0] != "head" or target.start is None:
            return None
        limit = _read_stage(stage + [target.path])
        if limit is None or limit[0].end is None:
            return None
        end = target.start + limit[0].end - 1
        target = ShellReadTarget(target.path, target.start,
                                 min(target.end, end) if target.end is not None else end)
    return [target]


def _joined(directory: str | None, path: str) -> str:
    if directory is None or path.startswith("/") or (len(path) > 1 and path[1] == ":"):
        return path
    return directory.rstrip("/") + "/" + path


_FIND_SAFE_OPTS = frozenset({
    "-H", "-L", "-P", "-a", "-o", "-and", "-or", "-not", "-xdev", "-mount",
    "-depth", "-follow", "-daystart", "-nowarn", "-warn", "-noleaf",
    "-ignore_readdir_race", "-noignore_readdir_race", "-regextype",
    "-xautofs", "-context", "-type", "-name", "-iname", "-lname", "-ilname",
    "-maxdepth", "-mindepth", "-size", "-mtime", "-mmin", "-atime", "-amin",
    "-ctime", "-cmin", "-newer", "-newermt", "-anewer", "-cnewer", "-perm",
    "-user", "-group", "-nouser", "-nogroup", "-uid", "-gid", "-empty",
    "-prune", "-path", "-ipath", "-regex", "-wholename", "-iwholename",
    "-inum", "-links", "-samefile", "-readable", "-writable", "-executable",
    "-true", "-false", "-fstype", "-used",
})


def find_read(command: str | None) -> tuple[tuple[str, ...], ShellReadTarget] | None:
    """``find DIR... -print -exec <read> {} \\;|+`` → ``(dirs, target)``.

    A traversal is a per-file read only when ``-print`` precedes the single
    ``-exec`` (the output then carries each file's name before its content),
    every predicate before it is a provably read-only filter, and the exec'd
    words form one provable read stage taking ``{}`` as its file operand.
    Anything else — ``-delete``/``-ok``/``-fprint`` mutations or file-output
    actions, a second ``-exec``, ``-print0``/``-printf`` output forms, or a
    non-read stage — stays unrecognized.
    """
    if not isinstance(command, str) or "find" not in command:
        return None
    placeholder = "\x00"
    tokens = _tokenize_command(command.replace("{}", placeholder))
    if tokens is None or not tokens or any(is_operator for _, is_operator in tokens):
        return None
    words = [value for value, _ in tokens]
    if not words or words[0] != "find" or len(words) < 4:
        return None
    index = 1
    directories: list[str] = []
    while index < len(words) and not words[index].startswith("-"):
        directories.append(words[index].rstrip("/") or "/")
        index += 1
    if not directories:
        return None
    printed = False
    while index < len(words):
        word = words[index]
        if word == "-print":
            printed = True
            index += 1
            continue
        if word == "-exec":
            break
        if word.startswith("-"):
            if word not in _FIND_SAFE_OPTS:
                return None
        index += 1
    if not printed or index >= len(words) or words[index] != "-exec":
        return None
    args: list[str] = []
    index += 1
    while index < len(words) and words[index] not in {";", "+"}:
        args.append(words[index])
        index += 1
    if index != len(words) - 1 or args.count(placeholder) != 1:
        return None
    found = _read_stage(args)
    if found is None or len(found) != 1 or found[0].path != placeholder:
        return None
    return tuple(directories), found[0]


_PURE_SEGMENT_HEADS = {"echo", "printf", "pwd", "true", ":"}

_PS_VARIABLE = re.compile(r"^\$([A-Za-z_]\w*)$")
_PS_BIND_EQ = re.compile(r"^\$([A-Za-z_]\w*)=(.*)$", re.DOTALL)
_PS_SLICE = re.compile(r"^\$([A-Za-z_]\w*)\[(-?\d+)(?:\.\.(-?\d+))?\]$")


def _ps_binding(stage: list[str]) -> tuple[str, list[str]] | None:
    """``$x = <words>`` / ``$x=<words>`` → the bound name and the command
    words its value comes from, else ``None``."""
    if not stage:
        return None
    match = _PS_VARIABLE.match(stage[0])
    if match is not None and len(stage) > 2 and stage[1] == "=":
        return match.group(1), stage[2:]
    match = _PS_BIND_EQ.match(stage[0])
    if match is not None:
        rest = ([match.group(2)] if match.group(2) else []) + stage[1:]
        return (match.group(1), rest) if rest else None
    return None


def _pure_segment(stage: list[str]) -> bool:
    """A segment that only writes to stdout and reads no file.

    Redirects and substitutions never reach this point (the tokenizer
    rejects them), so a bare ``echo``/``printf``/``pwd``/``true``/``:``
    head is always a no-op for read registration.
    """
    return bool(stage) and stage[0] in _PURE_SEGMENT_HEADS


# Concrete fix (to generalise): Windows WSL is invoked as
# ``wsl.exe -d <distro> -- bash -c "<inner>"``.  A read-only inner command is
# a read of the distro's file system; the UNC spelling
# ``\\wsl.localhost\<distro>\<path>`` is the same file as ``<path>``.
_WSL_INVOCATION = re.compile(
    r"^\s*wsl(?:\.exe)?\s+(?:-d\s+(?P<distro>[^\s\"']+)\s+)?(?:--\s+)?"
    r"(?:bash|sh)\s+-c\s+(?P<inner>.+?)\s*$",
    re.S)


def wsl_read_command(command: str | None) -> tuple[str, str] | None:
    """``wsl[.exe] -d <distro> [--] bash -c "<inner>"`` → ``(distro, inner)``.

    Only the plain form with a named distro is recognised; anything else
    (other options, no ``-d``) falls through to the ordinary shell parser.
    """
    if not isinstance(command, str):
        return None
    match = _WSL_INVOCATION.match(command)
    if match is None or not match.group("distro"):
        return None
    inner = match.group("inner").strip()
    if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in "\"'":
        inner = inner[1:-1]
    return (match.group("distro"), inner) if inner.strip() else None


def _wsl_unc_path(distro: str, path: str) -> str:
    """The WSL UNC identity of an absolute Linux path inside ``distro``."""
    text = str(path)
    return "//wsl.localhost/" + distro + text if text.startswith("/") else text


def parse_shell_read(command: str | None) -> ShellRead | None:
    """A command that only reads files in a fixed form, else ``None`` (A5).

    Allowed: an optional leading ``cd DIR &&``, then ``&&``-joined segments
    each of ``cat F…``, ``head -n N F``/``head -N F``, ``sed -n 'a,bp' F``,
    ``Get-Content F`` optionally windowed by its own flags or a
    ``Select-Object`` pipeline stage, a ``$x = Get-Content F`` binding whose
    ``$x[a..b]``/``$x[a]`` slice re-shows its lines, ``tail -n N F``, the one
    pipe form ``nl -ba F | sed -n 'a,bp'``, line-preserving ANSI stripping
    and head filters on a single fixed read, or an ``awk`` invocation that
    only prints from a single file (whole file or an ``NR`` window).  Several
    ``&&``-joined numbered pipes are fine; a numbered pipe mixed with a plain
    read is not.  Redirects other than ``2>&1`` and ``2>/dev/null``, ``;``,
    ``||``, other pipes, substitutions and wildcards are rejected by the
    tokenizer or here.

    WSL (concrete fix, to generalise): ``wsl.exe -d <distro> -- bash -c
    "<read>"`` is a read of the distro's files; its targets carry the
    ``//wsl.localhost/<distro>/<path>`` identity so that the WSL UNC spelling
    ``\\\\wsl.localhost\\<distro>\\...`` names the same file as the Linux path.
    """
    if not isinstance(command, str) or not command.strip():
        return None
    # fix1126-d (attr-pri2 P2-7): an ssh-wrapped read is a read of the remote
    # file; its path identity carries the host so local and remote files with
    # the same name never merge.
    remote = ssh_remote_command(command)
    if remote is not None:
        host, inner = remote
        inner_read = parse_shell_read(inner)
        if inner_read is None:
            return None
        return ShellRead(
            targets=tuple(ShellReadTarget(remote_scoped_path(host, target.path),
                                          target.start, target.end)
                          for target in inner_read.targets),
            numbered=inner_read.numbered,
        )
    wsl = wsl_read_command(command)
    if wsl is not None:
        distro, inner = wsl
        inner_read = parse_shell_read(inner)
        if inner_read is None:
            return None
        return ShellRead(
            targets=tuple(ShellReadTarget(_wsl_unc_path(distro, target.path),
                                          target.start, target.end)
                          for target in inner_read.targets),
            numbered=inner_read.numbered,
        )
    from src.engine.semantics.python_reads import python_read_ranges

    python_ranges = python_read_ranges(command)
    if python_ranges is not None:
        return ShellRead(tuple(ShellReadTarget(*row) for row in python_ranges), numbered=False)
    segments = _segments(command)
    relaxed = settings.enabled("RQ1_A1_SEGMENT_READS")
    if segments is None and relaxed:
        segments = _segments(command, semicolons=True)
    if segments is None:
        return None
    directory: str | None = None
    if len(segments) > 1 and len(segments[0]) == 1 and _is_cd(segments[0][0]):
        directory = _plain_path(segments[0][0][1])
        if directory is None:
            return None
        segments = segments[1:]
    targets: list[ShellReadTarget] = []
    numbered = False
    plain = 0
    bindings: dict[str, ShellReadTarget] = {}
    for segment in segments:
        if relaxed and len(segment) == 1 and _pure_segment(_unwrapped(segment[0])):
            # ``echo`` banners and no-ops accompany reads without being
            # one; skipping them registers the real read segments.
            continue
        if len(segment) == 1:
            stage = _unwrapped(segment[0])
            bound = _ps_binding(stage) if stage else None
            if bound is not None:
                # ``$lines = Get-Content F`` keeps its read for a later slice.
                name, rest = bound
                bound_read = _read_stage(_unwrapped(rest)) if rest else None
                if bound_read is None or len(bound_read) != 1:
                    return None
                bindings[name] = bound_read[0]
                continue
            sliced = _PS_SLICE.match(stage[0]) if len(stage) == 1 else None
            if sliced is not None:
                # ``$lines[a..b]``/``$lines[a]`` re-shows the bound read's
                # lines: a 0-based index on a 1-based line list.
                base = bindings.get(sliced.group(1))
                if base is None or base.start is None:
                    return None
                first_i = int(sliced.group(2))
                last_i = int(sliced.group(3) or sliced.group(2))
                if first_i < 0 or last_i < first_i:
                    return None
                end = base.start + last_i
                if base.end is not None:
                    end = min(end, base.end)
                if base.start + first_i > end:
                    return None
                found = [ShellReadTarget(base.path, base.start + first_i, end)]
            else:
                found = _read_stage(stage) if stage else None
            if (sliced is None and found is not None and stage
                    and stage[0] == "nl" and _nl_all_lines(stage[1:])):
                numbered = True
            else:
                plain += 1
        elif (len(segment) == 2 and segment[0][:2] == ["nl", "-ba"] and len(segment[0]) == 3
              and segment[1][0] == "sed"):
            path = _plain_path(segment[0][2])
            stage = _read_stage(segment[1] + [path or ""]) if path else None
            found = stage
            numbered = True
        else:
            found = _read_pipeline(segment)
            plain += 1
        if found is None:
            return None
        targets.extend(found)
    if numbered and plain:
        return None
    if not targets:
        return None
    return ShellRead(
        targets=tuple(ShellReadTarget(_joined(directory, t.path), t.start, t.end) for t in targets),
        numbered=numbered,
    )


_NUMBERED_LINE = re.compile(r"^\s*(\d+)\t")


def numbered_output_range(content: str | None) -> tuple[int, int] | None:
    """The consecutive line numbers an ``nl -ba … | sed`` output proves."""
    if not content:
        return None
    numbers = [int(match.group(1)) for line in content.splitlines()
               if (match := _NUMBERED_LINE.match(line))]
    if not numbers or numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        return None
    return numbers[0], numbers[-1]

_APPENDED_FILTERS = frozenset({"head", "tail", "grep"})


def premise_rework_eligible(command: str, missing_program: str | None) -> bool:
    """Prove the first trip did no earlier work before its missing program (§4.7)."""
    segments = _segments(command)
    if not segments or any(len(segment) != 1 for segment in segments):
        return False
    if len(segments) == 1:
        return True
    for segment in segments:
        words = segment[0]
        head = words[0].replace("\\", "/").rsplit("/", 1)[-1]
        if missing_program is not None and head == missing_program:
            return True  # && stops here; later segments cannot have run.
        if _is_cd(words):
            continue
        if head not in _READ_ONLY or not _READ_ONLY[head](words[1:]):
            return False
    return False


def appended_filter_base(command: str | None) -> str | None:
    """The command before one appended ``| head``/``| tail``/``| grep`` stage.

    Only a listed command whose last pipe stage is one of these filters
    qualifies (expansion 2.0 A.2); the base is returned as written.
    """
    if classify_command(command) is None:
        return None
    tokens = _tokenize_command(command.strip())
    if tokens is None:
        # A proven effect does not necessarily provide literal command words
        # (for example a read with a Git directory query argument).
        return None
    pipes = [index for index, (value, operator) in enumerate(tokens) if operator and value == "|"]
    if not pipes or tokens[pipes[-1] + 1][0] not in _APPENDED_FILTERS:
        return None
    if any(operator and value == "&&" for value, operator in tokens[pipes[-1]:]):
        return None
    base = command.strip()[:command.strip().rfind("|")].rstrip()
    if _tokenize_command(base) != tokens[:pipes[-1]] or classify_command(base) is None:
        return None
    return base
