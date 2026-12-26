"""What one shell command really shows about the checks inside it (V26).

A command can hold several sub-commands and its exit code only speaks for
some of them.  :func:`check_results` therefore returns one result per check:
``pass`` needs an exit code that depends on that check, a printed exit code of
that check, or the check tool's own success line; ``fail`` needs a failure in
the output; ``ran`` is a script that ended with exit 0 without stating a
result; everything else, such as a check that may have been skipped, is
``unproven``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from src.engine.detection.redundancy.staged_finish import (
    _BACKGROUND,
    _BROWSER,
    _EXIT,
    _FAIL_TEXT,
    _LOOKUP,
    _NOT_A_RUN,
    _PROBE,
    _RUN,
    _SHELL as _STAGED_SHELL,
    _STATIC,
    _TEST,
)

_SHELL = _STAGED_SHELL | frozenset({"exec_command", "shell_command"})

_HERE_STRING = re.compile(r"@(['\"])[ \t]*\r?\n.*?\r?\n\1@", re.S)
_HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n.*?\n[ \t]*\2(?=\n|$)", re.S)
_ESCAPED_QUOTE = re.compile(r"\\[\"\\](?![\s;)|]|$)")
_OPEN, _CLOSE = "({[", ")}]"


def _literal_end(text: str, index: int) -> int | None:
    """End of the quoted or here-document text at *index*; -1 when unclosed."""
    char = text[index]
    if char == "@" and text[index + 1 : index + 2] in ("'", '"'):
        match = _HERE_STRING.match(text, index)
        return match.end() if match else None
    if char == "<" and text.startswith("<<", index):
        match = _HEREDOC.match(text, index)
        return match.end() if match else None
    if char not in "'\"":
        return None
    index += 1
    while index < len(text):
        if text[index] == char:
            return index + 1
        # ``\"`` is an escape, except where a Windows folder ends a string.
        escaped = char == '"' and (
            text[index] == "`" or _ESCAPED_QUOTE.match(text, index)
        )
        index += 2 if escaped else 1
    return -1


def strip_comments(text: str) -> str:
    """*text* without ``# ...`` comments outside quotes and here-documents."""
    kept: list[str] = []
    start = index = 0
    while index < len(text):
        end = _literal_end(text, index)
        if end == -1:
            break
        if end is not None:
            index = end
        elif text[index] == "#" and (index == 0 or text[index - 1] in " \t\n;&|("):
            kept.append(text[start:index])
            end = text.find("\n", index)
            start = index = len(text) if end == -1 else end
        else:
            index += 1
    return "".join(kept) + text[start:]


def split_top_level(text: str, separators: tuple[str, ...]) -> list[tuple[str, str]]:
    """``(part, separator after it)``, ignoring quotes and nested brackets."""
    parts: list[tuple[str, str]] = []
    start = index = depth = 0
    while index < len(text):
        end = _literal_end(text, index)
        if end == -1:
            return [(text, "")]
        if end is not None:
            index = end
            continue
        char = text[index]
        if char in "`\\" and text[index + 1 : index + 2] in ("\n", "\r"):
            index += 2
            continue
        depth += (char in _OPEN) - (char in _CLOSE)
        if depth <= 0:
            depth = 0
            found = next((s for s in separators if text.startswith(s, index)), None)
            if found:
                parts.append((text[start:index].strip(), found))
                index += len(found)
                start = index
                continue
        index += 1
    parts.append((text[start:].strip(), ""))
    return [(part, sep) for part, sep in parts if part]


def split_statements(text: str) -> list[tuple[str, str]]:
    return split_top_level(text, ("&&", "||", ";", "\n"))


def pipeline(text: str) -> list[str]:
    return [part for part, _ in split_top_level(text, ("||", "|")) if part]


def blocks(text: str) -> list[str]:
    """Bodies of the top-level ``{...}`` groups of one statement."""
    found: list[str] = []
    index = depth = start = 0
    while index < len(text):
        end = _literal_end(text, index)
        if end is not None and end > 0:
            index = end
            continue
        if text[index] == "{":
            if depth == 0:
                start = index + 1
            depth += 1
        elif text[index] == "}" and depth:
            depth -= 1
            if depth == 0:
                found.append(text[start:index])
        index += 1
    return found


_COMPOUND = re.compile(
    r"^(if|elseif|else|foreach|for|while|try|catch|finally|switch|do|function)\b",
    re.I,
)
_KEYWORD = re.compile(r"^(then|do|else|if|elif|while|time|!)\s+", re.I)
_LITERAL_STAGE = re.compile(r"^(@?['\"])")
#: The program text is on the command line or on stdin, not in a file.
_INLINE = re.compile(
    r"^(?:&\s*)?\S*(?:python3?|py|node|bun|deno|ruby|\$\w+)(?:\.exe)?[\"']?"
    r"(?:\s+-[\w=-]+)*?\s+(?:-c|-e|--eval|-|<<)(?=\s|['\"]|$)",
    re.I,
)
#: Inline code that ends in an error when what it looks at is wrong.
_ASSERTS = re.compile(
    r"\bassert\b|\bthrow\b|\braise\b|sys\.exit|process\.exit|exitCode"
    r"|py_compile|compileall|ast\.parse",
)
_DOUBT = re.compile(r"\b(MISMATCH|MISSING|BROKEN|TIMEOUT|FAIL(?:ED|URE)?|ERROR)\b")
#: What a failed test states, rather than a build or type error.
_TEST_FAILURE = re.compile(
    r"\b[1-9]\d* (?:failed|errors?)\b|\bFAILED\b|\bFAIL\b|AssertionError|✖ \d+ problem",
    re.I,
)
_CRASH = re.compile(
    r"\bERR_[A-Z_]+\b|\bMODULE_NOT_FOUND\b|Cannot find (?:module|package)"
    r"|command not found|is not recognized as"
    r"|\[stderr\]\s*(?:\w*Error\b|error:)"
)
#: ``(command, its own success line)``.
_SUCCESS_LINES = tuple(
    (re.compile(tool, re.I), re.compile(line, re.M))
    for tool, line in (
        (
            r"pytest|vitest|jest|playwright\s+test"
            r"|\b(npm|pnpm|yarn|bun)\b.*\btest|node\s+--test",
            r"\b[1-9]\d* passed\b|^\S?\s*pass [1-9]\d*\s*$",
        ),
        (r"unittest", r"^OK\b"),
        (r"\bzig\b.*\btest", r"All \d+ tests? passed"),
        (r"\bcargo\s+test", r"test result: ok"),
        (r"\bgo\s+test", r"^ok\s+\S"),
        (r"\bbuild\b", r"\bbuilt in [\d.]+ ?m?s|Compiled successfully|Build succeeded"),
        (r"\bruff\s+check", r"All checks passed"),
        (r"\bruff\s+format", r"^\d+ files? already formatted"),
        (r"\bmypy\b|\bpyright\b", r"no issues found|\b0 errors\b"),
        (
            r"\.(py|mjs|cjs|js|ts|sh|ps1)\b|\s-[ce]?(\s|$)|<<",
            r"\bALL (?:CHECKS |TESTS )?PASS(?:ED)?\b"
            r"|\b(?:[Ff]ail(?:ures|ed)|[Mm]ismatches)\s*[:=]\s*0\b",
        ),
    )
)
#: The exit code of the last command.  PowerShell's ``$?`` is a truth value:
#: ``exit $?`` after a failure ends the process with 0.
_POWERSHELL_STATUS = r"\$\{?LASTEXITCODE\}?"
_BASH_STATUS = r"\$\{?\?\}?"
#: ``if ($LASTEXITCODE -ne 0) { exit 1 }``: later statements run only when the
#: check passed, and the call fails when it did not.  Quotes are blanked first.
_STOPS_ON_FAILURE = re.compile(
    r"^if\s*\(\s*(?:\$LASTEXITCODE(?:\s+-ne\s+0)?|(?:-not\s+|!\s*)\$\?"
    r"|\$(?P<name>\w+)\s+-ne\s+0)\s*\)\s*\{(?:(?!\bexit\b|\breturn\b)[^{}])*?"
    r"(?:\bexit\s+(?:\$LASTEXITCODE|\$(?P=name)|[1-9]\d*)\b|\bthrow\b)",
    re.I,
)
#: ``if ($LASTEXITCODE -eq 0) { 'compile ok' }``
_SAYS_ON_SUCCESS = re.compile(
    r"^if\s*\(\s*\$LASTEXITCODE\s+-eq\s+0\s*\)\s*\{\s*(?:Write-Output\s+|echo\s+)?"
    r"(['\"])([^'\"$]+)\1\s*\}",
    re.I,
)
_LITERAL_ASSIGNMENT = re.compile(r"^\$[\w:]+\s*=\s*['\"@\[]")
_RUNS_ON_SUCCESS = re.compile(
    r"^if\s*\(\s*(?:\$LASTEXITCODE\s+-eq\s+0|\$\?)\s*\)\s*\{", re.I
)
_SET_OPTION = re.compile(r"([-+])(\w+)(?:\s+(?![-+])(\w+))?")
#: Prints help or a list of tests instead of running anything.
_SHOWS_ONLY = re.compile(
    r"\s--(?:help|collect-only|co|list|listTests|dry-run)(?=\s|$)|\s-h\s*$", re.I
)
_SHELL_EXE = r"\b(?:bash|sh|zsh|pwsh|powershell)(?:\.exe)?"
#: ``bash -lc '...'``; group 1 is the quoted command.
_NESTED_SHELL = re.compile(
    rf"^(?:&\s*)?(?:'[^']*{_SHELL_EXE}'|\"[^\"]*{_SHELL_EXE}\"|\S*{_SHELL_EXE})\s+"
    r"(?:-\S+\s+)*?-(?:\w*c|Command)\s+(.*)$",
    re.I | re.S,
)
#: Pipeline stages that leave ``$LASTEXITCODE`` as the check set it.
_CMDLET = re.compile(
    r"^(?:[A-Za-z]+-[A-Za-z]+|select|where|sort|tee|measure|foreach|ft|fl|%|\?)(?=[\s{]|$)",
    re.I,
)
_BASH_OPENS = re.compile(r"^(?:(?:then|do|else)\s+)?(?:if|for|while|until|case)\b")
_BASH_CLOSES = re.compile(r"^(?:fi|done|esac)\b")


class CheckResult(NamedTuple):
    kind: str  # behavior | static
    status: str  # pass | fail | ran (exit 0, no result stated) | unproven
    label: str
    command: str


@dataclass
class _Check:
    kind: str
    label: str
    command: str
    body: str
    inline: bool
    position: int
    status: str = "unproven"
    printed: bool = False
    #: The call ends with this check's own exit code.
    last: bool = False
    #: Last statement that can only have run if this check passed; -1 for none.
    gate: int = -1
    in_block: bool = False
    #: A later pipeline stage may cut or drop its output.
    filtered: bool = False
    #: What the exit codes alone say about it.
    by_exit: str = "unproven"
    dependents: list["_Check"] = field(default_factory=list)


def _mask(text: str) -> str:
    """Quoted prose and data parsing must not look like a check that ran."""
    return re.sub(
        r"ConvertFrom-Json|'[^'\n]*\s[^'\n]*'|\"[^\"\n]*\s[^\"\n]*\"",
        lambda m: "",
        text,
    )


def _find_check(
    statement: str, description: str
) -> tuple[str, str, str, str, list[str] | None] | None:
    """``(kind, label, command, body, later stages)`` of the check in a pipeline.

    The stages are ``None`` when the exit code says nothing about the check:
    ``! pytest``, or a check inside ``( ... )``.
    """
    stages = pipeline(statement)
    literal = ""
    for number, stage in enumerate(stages):
        if _LITERAL_STAGE.match(stage) and not stage.startswith(('"$', "'$")):
            literal = stage
            continue
        later: list[str] | None = stages[number + 1 :]
        if re.match(r"^(?:\w+\s+)?!\s|^\(", stage):
            later = None
        stage = _KEYWORD.sub("", stage)
        if _LOOKUP.match(stage) or _NOT_A_RUN.search(stage) or "--version" in stage:
            continue
        if _NESTED_SHELL.match(stage):
            continue
        if _INLINE.match(stage):
            body = f"{literal}\n{stage}"
            if not (_TEST.search(body) or _STATIC.search(body)):
                return None
            kind = "behavior" if _TEST.search(body) else "static"
            label = f'inline script "{description}"' if description else "inline script"
            return kind, label, stage.split("\n", 1)[0], body, later
        shown = _mask(stage)
        if _SHOWS_ONLY.search(shown):
            continue
        if _BROWSER.search(shown):
            return None
        if _TEST.search(shown) or (_RUN.search(stage) and not _STATIC.search(shown)):
            kind = "behavior"
        elif _STATIC.search(shown) or _PROBE.search(stage):
            kind = "static"
        else:
            continue
        label = " ".join(re.sub(r"^&\s*", "", stage).split())
        return kind, label, stage, stage, later
    return None


def _printed_status(name: str, later: list[str], output: str) -> int | None:
    """Exit code that a later statement printed from variable *name*."""
    for statement in later:
        match = re.search(rf"([\w:=-]*[\w:=])\s*{name}(?!\w)", statement, re.I)
        if match and re.search(r"['\"]|^echo\b", statement):
            shown = re.findall(re.escape(match.group(1)) + r"\s*(-?\d+)", output)
            if shown:
                # The same words can report several checks: any failure counts.
                return next((int(code) for code in shown if int(code)), 0)
    return None


def _bare(text: str) -> str:
    return re.sub(r"'[^']*'|\"[^\"]*\"", "''", text)


def _may_end_clean(text: str) -> bool:
    """True when *text* can end the script early with exit code 0."""
    text = _bare(text)
    if _STOPS_ON_FAILURE.match(text) or re.match(r"function\b|\w+\s*\(\)", text):
        return False
    word = "exit|return" if re.match(r"(?:then\s+)?(?:if|return)\b", text) else "exit"
    return any(
        not re.fullmatch(r"[1-9]\d*", code)
        for code in re.findall(rf"(?<![\w$.-])(?:{word})\b[ \t]*([^\s;}}]*)", text)
    )


def _shell_option(earlier: list[str], letter: str | None, name: str) -> bool:
    """Whether ``set`` left this bash option on."""
    on = False
    for text in earlier:
        for sign, flags, value in (
            _SET_OPTION.findall(text) if re.match(r"set\s", text) else ()
        ):
            if (letter and letter in flags) or ("o" in flags and value == name):
                on = sign == "-"
    return on


def _maybe_skipped(statements: list[tuple[str, str]], index: int, bash: bool) -> bool:
    """``a || check``, an early exit, or a bash branch that may not be taken."""
    earlier = [text for text, _ in statements[:index]]
    if index and statements[index - 1][1] == "||" or any(map(_may_end_clean, earlier)):
        return True
    opened = [text for text, _ in statements[: index + 1] if _BASH_OPENS.match(text)]
    closed = [text for text in earlier if _BASH_CLOSES.match(text)]
    return bash and len(opened) > len(closed)


def _walk(
    statements: list[tuple[str, str]],
    *,
    output: str,
    ok: bool,
    bash: bool,
    description: str,
    in_block: bool,
    checks: list[_Check],
) -> list[_Check]:
    """Collect the checks of one statement list and settle what exits prove."""
    own: list[_Check] = []
    texts = [text for text, _ in statements]
    status = _BASH_STATUS if bash else _POWERSHELL_STATUS
    for index, (text, _) in enumerate(statements):
        earlier, later = texts[:index], texts[index + 1 :]
        seps = [sep for _, sep in statements[index:-1]]
        if _COMPOUND.match(text) and blocks(text):
            inner = [
                _walk(
                    split_statements(body),
                    output=output,
                    ok=ok,
                    bash=bash,
                    description=description,
                    in_block=True,
                    checks=checks,
                )
                for body in blocks(text)
            ]
            if _RUNS_ON_SUCCESS.match(text) and own and own[-1].position == index - 1:
                own[-1].dependents = inner[0]
            continue
        found = _find_check(text, description)
        if found is None or _LITERAL_ASSIGNMENT.match(text):
            continue
        kind, label, command, body, stages = found
        check = _Check(kind, label, command, body, label.startswith("inline script"), index)
        check.filtered = bool(stages)
        own.append(check)
        checks.append(check)
        # PowerShell keeps the code of the last program in a pipeline, which
        # cmdlets leave alone; bash reports the last stage.
        if stages is None or _maybe_skipped(statements, index, bash):
            exact = False
        elif bash:
            exact = not stages or _shell_option(earlier, None, "pipefail")
        else:
            exact = all(map(_CMDLET.match, stages))
        if not exact:
            continue
        following = later[0] if later else ""
        assigned = re.match(rf"\$?(\w+)\s*=\s*{status}$", following, re.I)
        name = assigned.group(1) if assigned else ""
        if name and any(re.match(rf"\$?{name}\s*=", t, re.I) for t in later[1:]):
            name = ""  # overwritten, so it no longer holds this check's code
        variable = rf"\$\{{?{name}\}}?"
        if name:
            printed = _printed_status(variable, later[1:], output)
        else:
            printed = _printed_status(status, later[:1], output)
        said = _SAYS_ON_SUCCESS.match(following)
        if said and said.group(2) in output:
            printed = 0
        if printed is not None:
            check.status = "pass" if printed == 0 else "fail"
            check.printed = True
            continue
        exits = re.match(rf"exit\s+{status}$", following, re.I) or (
            name and re.match(rf"exit\s+{variable}$", texts[-1], re.I)
        )
        check.last = not in_block and bool(exits or not later)
        check.in_block = in_block
        if _STOPS_ON_FAILURE.match(_bare(following)):
            check.gate = len(statements)
        else:
            check.gate = index + next(
                (n for n, sep in enumerate(seps) if sep != "&&"), len(seps)
            )
        if not ok or in_block:
            continue
        guard = _STOPS_ON_FAILURE.match(_bare(following))
        if name and later[1:]:
            guard = _STOPS_ON_FAILURE.match(_bare(later[1]))
        guarded = guard and (guard.group("name") or name).casefold() == name.casefold()
        chained = all(sep == "&&" for sep in seps)
        errexit = (
            bash
            and _shell_option(earlier, "e", "errexit")
            and (not index or statements[index - 1][1] != "&&")
            and (not seps or seps[0] in (";", "\n"))
        )
        if exits or guarded or chained or errexit:
            check.status = "pass"
    return own


def _is_script(check: _Check) -> bool:
    return check.inline or not _TEST.search(check.command) and bool(
        _RUN.search(check.command)
    )


_PACKAGE_SCRIPT = re.compile(
    r"^(?:npm|pnpm)(?:\.cmd)?\s+(?:run\s+(?=[\w:.-])|(?=test\b))([\w:.-]+)"
    r"(?!.*\s(?:--silent|-s)\b)",
    re.I | re.S,
)
#: Programs that never start another package script, so a script title in the
#: output after theirs belongs to the command line of the call.
_STARTS_NOTHING = re.compile(
    r"^(?:(?:npx|bunx|uv\s+run|(?:npm|pnpm)\s+exec)\s+(?:--\s+|--no-install\s+)?"
    r"|python3?\s+-m\s+)?"
    r"(?:tsc|vue-tsc|eslint|vite\s+build|vitest|jest|mocha|prettier|biome|stylelint"
    r"|svelte-check|astro\s+(?:check|build)|next\s+(?:lint|build)|playwright\s+test"
    r"|ruff|mypy|pyright|pytest|unittest|node\s+--(?:check|test))(?=\s|$)",
    re.I,
)
#: ``> app@1.0.0 build`` and, on the next line, what the script runs.
_SCRIPT_TITLE = re.compile(r"^> \S+ [\w:.-]+[ \t]*\n> (.+)$", re.M)


def _title(check: _Check) -> str | None:
    """The first line that the tool prints when it starts."""
    script = _PACKAGE_SCRIPT.match(check.command)
    if script:
        return rf"^> \S+ {re.escape(script.group(1))}[ \t]*\n> "
    if re.search(r"\bvitest\b", check.command):
        return r"^\s*RUN\s+v\d"
    if re.search(r"\bpytest\b", check.command):
        return r"^=+ test session starts"
    return None


def _started_at(check: _Check, checks: list[_Check], output: str) -> int | None:
    """Where the output of this check begins; ``None`` when that is not certain."""
    title = _title(check)
    if title is None or sum(_title(other) == title for other in checks) > 1:
        return None
    found = [match.start() for match in re.finditer(title, output, re.M)]
    return found[0] if len(found) == 1 else None


def _printed_alone(check: _Check, own: str) -> bool:
    """*own* is clean, complete and holds nothing that another script printed."""
    if _FAIL_TEXT.search(own) or _CRASH.search(own):
        return False
    programs = (
        [part for body in _SCRIPT_TITLE.findall(own) for part, _ in split_statements(body)]
        if _PACKAGE_SCRIPT.match(check.command)
        else [check.command]
    )
    if not programs or not all(map(_STARTS_NOTHING.match, programs)):
        return False
    # A test can start anything, so its own summary has to be there as well.
    return not any(map(_TEST.search, programs)) or any(
        name.search(program) and line.search(own)
        for program in programs
        for name, line in _SUCCESS_LINES
    )


def _could_be_own_failure(check: _Check, rest: str) -> bool:
    """True when a failure in *rest* may be this check's own, not a later one's."""
    if _TEST.search(check.command) and _TEST_FAILURE.search(rest):
        return True
    script = _PACKAGE_SCRIPT.match(check.command)
    if script is None:
        return False
    word = script.group(1).casefold()
    return any(
        word in line.casefold() and _FAIL_TEXT.search(line)
        for line in rest.splitlines()
    )


def _after_failed_chain(
    check: _Check, top: list[_Check], statements: list[tuple[str, str]]
) -> bool:
    """True when this check follows a failed one through ``&&`` only."""
    previous = None
    for other in top:
        if other is check:
            break
        previous = other
    if previous is None or previous.status != "fail":
        return False
    if check.position <= previous.position:
        return False
    seps = [sep for _, sep in statements[previous.position : check.position]]
    return bool(seps) and all(sep == "&&" for sep in seps)


def _clear_bystanders(
    checks: list[_Check],
    output: str,
    ok: bool,
    statements: list[tuple[str, str]],
) -> None:
    """Take back a failure that the output puts on another check of the call.

    Only when the output shows where the next check of the command line starts.
    A script can run other scripts, so a title alone does not show that.
    """
    top = [check for check in checks if not check.in_block]
    shown = output.split("\n[stderr]", 1)[0]
    failed = [check for check in checks if check.status == "fail"]
    for number, check in enumerate(top):
        if check.status != "fail" or check.printed or _is_script(check):
            continue
        start = 0 if number == 0 else _started_at(check, checks, output)
        if start is None:
            continue
        if number + 1 == len(top):
            # The call ended with this check's own exit code 0.
            own = output[start:]
            if ok and check.by_exit == "pass" and not (
                _FAIL_TEXT.search(own) or _CRASH.search(own)
            ):
                check.status = "pass"
            continue
        following = top[number + 1]
        end = _started_at(following, checks, output)
        if end is None or end <= start or not _printed_alone(check, output[start:end]):
            continue
        if following.position <= check.gate:
            # The failure after the boundary may still be this check's own.
            if not _could_be_own_failure(check, shown[end:]):
                check.status = "pass"
        elif _FAIL_TEXT.search(shown, end):
            check.status = "unproven"
    for check in failed[1:]:
        if check.status == "pass" or check.filtered or "(Omitted " in output:
            continue
        title = _title(check)
        if _PACKAGE_SCRIPT.match(check.command) or (
            title is not None
            and not check.printed
            and _after_failed_chain(check, top, statements)
        ):
            if title is None or not re.search(title, output, re.M):
                check.status = "unproven"  # an earlier failure kept it from running


def check_results(
    tool: str,
    args: Mapping[str, Any],
    output: str,
    success: bool,
    *,
    separate: bool = False,
) -> list[CheckResult]:
    """Every check one shell call ran, with what the call shows about it.

    *separate* (V27): one failing check is not held against the others when the
    output shows which of them failed.
    """
    low_tool = str(tool or "").strip().casefold()
    if low_tool not in _SHELL or _BACKGROUND.search(output):
        return []
    ok = success and all((a or b) in ("0", "") for a, b in _EXIT.findall(output[-200:]))
    checks: list[_Check] = []
    command_text = str(args.get("command") or args.get("cmd") or "")
    statements = split_statements(strip_comments(command_text))
    _walk(
        statements,
        output=output,
        ok=ok,
        bash=low_tool in ("bash", "shell", "exec_command", "shell_command"),
        description=" ".join(str(args.get("description") or "").split())[:60],
        in_block=False,
        checks=checks,
    )
    broken = bool(_FAIL_TEXT.search(output) or _CRASH.search(output))
    # An added or removed line of a diff is not a line the check printed.
    said = "\n".join(x for x in output.splitlines() if not x.startswith(("+", "-")))
    for check in checks:
        check.by_exit = check.status
        said_so = False
        for name, line in _SUCCESS_LINES:
            if name.search(check.command):
                # A success line cannot speak for two checks of the same tool.
                rivals = sum(bool(name.search(c.command)) for c in checks)
                said_so = rivals == 1 and line.search(said) is not None
                break
        if check.printed and (check.status == "fail" or broken and len(checks) > 1):
            continue
        if broken or not ok and (check.last or not (said_so or check.printed)):
            check.status = "fail"
        elif said_so:
            if separate and not ok and check.gate != len(statements):
                # A success line in a failed call is not proof on its own.
                check.status = "fail"
            else:
                check.status = "pass"
        elif check.status == "pass" and _is_script(check):
            # Exit 0 of a script shows that it ran, not what it found.
            if _DOUBT.search(output):
                check.status = "unproven"
            elif not _ASSERTS.search(check.body):
                check.status = "ran"
    for check in checks:
        if check.status == "unproven" and any(
            c.status == "pass" for c in check.dependents
        ):
            check.status = "pass"
    if separate and len(checks) > 1:
        _clear_bystanders(checks, output, ok, statements)
    return [
        CheckResult(c.kind, c.status, c.label[:90], c.command) for c in checks
    ]
