"""Where a shell command writes, for matching a user's "do not edit" (V26).

The user's words cover an action only when its target or its operation matches,
so both are worked out before anything is blocked: plain variables,
``Join-Path``, literal lists and changes of folder are followed.  A command that
certainly writes or deletes at a place that stays unknown is reported as
``None``; a script that merely looks as if it might write is not reported.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Iterator

from src.engine.detection.redundancy.check_evidence import (
    _HERE_STRING,
    _HEREDOC,
    _INLINE,
    _NESTED_SHELL,
    _literal_end,
    blocks,
    pipeline,
    split_statements,
    strip_comments,
)

#: Stands for the temp folder, wherever it is on this machine.
_TEMP = "/tg-temp-folder"
_TEMP_VARIABLE = r"\$\{?env:(?:TEMP|TMP|TMPDIR)\}?"
#: ``mktemp`` with ``-p`` or a relative template makes its file elsewhere.
_MKTEMP = (
    r"mktemp(?:\s+-t\s+[\w.-]+|\s+-[dqu]+|\s+--directory|\s+--suffix=\S+"
    r"|\s+[\"']?/tmp/[\w./-]+[\"']?)*\s*"
)
_TEMP_EXPRESSION = re.compile(
    rf"{_TEMP_VARIABLE}|%(?:TEMP|TMP)%|\$\{{?TMPDIR(?::-/tmp)?\}}?"
    r"|\[(?:System\.)?IO\.Path\]::GetTemp(?:Path|FileName)\(\)|\(New-TemporaryFile\)"
    rf"|\$\({_MKTEMP}\)|`{_MKTEMP}`",
    re.I,
)
_SETS_TEMP = re.compile(
    rf"^(?:{_TEMP_VARIABLE}\s*=\s*(.*)|(?:export\s+)?(?:TMPDIR|TEMP|TMP)=(\S*))$",
    re.I | re.S,
)
_VALUE = r"(?:'[^']*'|\"[^\"]*\"|[^\s'\"();|&]+)"
_JOIN_PATH = re.compile(
    rf"\(?\s*Join-Path\s+(?:-Path\s+)?({_VALUE})\s+(?:-ChildPath\s+)?({_VALUE})\s*\)?",
    re.I,
)
_ASSIGNMENT = re.compile(r"^(?:\$(?:\w+:)?|export\s+)?(\w+)\s*=\s*(.*)$", re.S)
_LITERAL_LIST = re.compile(rf"^@?\(?\s*{_VALUE}(?:\s*,\s*{_VALUE})*\s*\)?$")
_CHANGE_FOLDER = re.compile(
    rf"^(cd|chdir|sl|Set-Location|pushd|Push-Location)\s+"
    rf"(?:-(?:Literal)?Path\s+)?({_VALUE})\s*$",
    re.I,
)
_LOOP = re.compile(
    r"^(?:foreach\s*\(\s*\$(\w+)\s+in\s+([^{]*)\)\s*\{|for\s+(\w+)\s+in\s+(.*)$)",
    re.I | re.S,
)
_COMPILER_OUTPUT = re.compile(
    rf"\b(?:gcc|g\+\+|clang|clang\+\+|cc)\b.*?\s(?-i:-o)\s*({_VALUE})", re.I | re.S
)
_CONTENT_HEAD = re.compile(
    r"^(?:Set-Content|Add-Content|Clear-Content|Out-File|Tee-Object)\b", re.I
)
_NAMED_TARGET = re.compile(rf"\s-(?:LiteralPath|FilePath|Path)\s+({_VALUE})", re.I)
_FIRST_TARGET = re.compile(rf"^\S+\s+(?!-)({_VALUE})")
_OUT_FILE = re.compile(rf"\s-OutFile\s+({_VALUE})", re.I)
#: Values of these options are not paths.
_OPTION_VALUE = re.compile(
    rf"\s-(?:ErrorAction|EA|ErrorVariable|ItemType|Type|Encoding|Filter|Include|Exclude"
    rf"|Depth)\s+{_VALUE}",
    re.I,
)
_WRITE_HEAD = re.compile(
    r"^(?:sudo\s+)?(?:(rm|rmdir|del|erase|Remove-Item|mv|move|Move-Item|Rename-Item)"
    r"|cp|copy|Copy-Item|touch|mkdir|md|New-Item|truncate|tee|Tee-Object|Set-Content"
    r"|Add-Content|Clear-Content|Out-File|sed\s+(?:-\S+\s+)*-\w*i\S*)(?=\s|$)",
    re.I,
)
_TO_UNKNOWN_FILE = re.compile(r"(?:^|\s)\d?>>?\s*[\"']?\$(?!null\b)", re.I)
_PREVIEW = re.compile(r"\s-WhatIf\b|^git\s+clean\s+(?:\S+\s+)*(?:-\w*n|--dry-run)", re.I)
_GIT_FOLDER = re.compile(rf"^git\s+-C\s+({_VALUE})\s+", re.I)
_THIS_FOLDER = re.compile(
    r"\(\s*(?:Get-Location|pwd)\s*\)(?:\.Path)?|\$PWD(?:\.Path)?|\$\(pwd\)", re.I
)
_RESOLVED = re.compile(
    rf"\(\s*Resolve-Path\s+(?:-(?:Literal)?Path\s+)?({_VALUE})\s*\)(?:\.Path)?", re.I
)
_SCRIPT_WRITE = re.compile(
    r"""open\(\s*r?['"]([^'"]+)['"]\s*,\s*['"][wax]"""
    r"""|Path\(\s*r?['"]([^'"]+)['"]\s*\)\.write_(?:text|bytes)"""
    r"""|os\.(?:remove|unlink|mkdir|makedirs)\(\s*r?['"]([^'"]+)['"]"""
    r"""|shutil\.rmtree\(\s*r?['"]([^'"]+)['"]"""
    r"""|(?:writeFile|appendFile|mkdir|rm|unlink)(?:Sync)?\(\s*['"]([^'"]+)['"]""",
)
_SCRIPT_WRITES_SOMEWHERE = re.compile(
    r"\.write_(?:text|bytes)\(|\bopen\([^)\n]*,\s*['\"][wax]b?\+?['\"]"
    r"|\bos\.(?:remove|unlink|rename|replace|rmdir)\(|\bshutil\.(?:rmtree|copy\w*|move)\("
    r"|\b(?:writeFile|appendFile|rm|unlink|rename|copyFile)(?:Sync)?\("
)
_SCRIPT_TEMP = re.compile(r"\btempfile\b|tmpdir\(\)|\bTE?MP(?:DIR)?\b")
#: These change the folder they run in without naming a file.
_CHANGES_FOLDER_CONTENT = re.compile(
    r"^(?:&\s*)?(?:git\s+(?:apply|clean|reset\s+--hard|checkout|switch|restore"
    r"|stash(?!\s+(?:list|show))|pull|merge|rebase|revert|cherry-pick|commit)"
    r"|(?:npm|pnpm|yarn|bun)\s+(?:i|install|ci|add|remove|uninstall|update|upgrade)"
    r"|(?:cargo|uv|poetry|go)\s+(?:add|remove|update|get|mod\s+tidy))\b",
    re.I,
)


def _unquote(value: str) -> str:
    return value.strip().strip("'\"")


def _is_absolute(path: str) -> bool:
    return bool(re.match(r"^([A-Za-z]:)?[\\/]|^~", path))


def _join(folder: str, name: str) -> str:
    return f"{folder.rstrip('/')}/{name}"


def _outside_quotes(text: str) -> str:
    """*text* without quoted parts that hold more than a path."""
    kept: list[str] = []
    index = 0
    while index < len(text):
        end = _literal_end(text, index)
        if end is not None and end > 0:
            part = text[index:end]
            kept.append("''" if re.search(r"[>\s]", part) else part)
            index = end
        else:
            kept.append(text[index])
            index += 1
    return "".join(kept)


class _Scope:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        #: Folder relative to the call's own; ``None`` when unknown.
        self.folder: str | None = ""
        self.stack: list[str | None] = []
        self.temp = _TEMP

    def copy(self) -> _Scope:
        other = _Scope()
        other.values, other.stack = dict(self.values), list(self.stack)
        other.folder, other.temp = self.folder, self.temp
        return other

    def join(self, branches: list[_Scope]) -> None:
        """Continue after branches of which any, or none, may have run."""
        if any(branch.folder != self.folder for branch in branches):
            self.folder = None
        if any(branch.temp != self.temp for branch in branches):
            self.temp = "$unknown"
        for branch in branches:
            for name, value in branch.values.items():
                known = self.values.get(name)
                if known is None or in_temp_folder(known):
                    self.values[name] = value

    def expand(self, text: str) -> str:
        text = _TEMP_EXPRESSION.sub(lambda m: self.temp, text)
        text = _THIS_FOLDER.sub(".", text)
        text = re.sub(r"\$\(\[guid\][^()]*(?:\([^()]*\)[^()]*)*\)", "guid", text, flags=re.I)
        text = re.sub(
            r"\$\{?(?:env:)?(\w+)\}?",
            lambda m: self.values.get(m.group(1).casefold(), m.group(0)),
            text,
        )
        text = _RESOLVED.sub(r"\1", text)
        for _ in range(4):
            joined = _JOIN_PATH.sub(
                lambda m: f'"{_join(_unquote(m.group(1)), _unquote(m.group(2)))}"', text
            )
            if joined == text:
                break
            text = joined
        return text

    def assign(self, name: str, expression: str) -> bool:
        """Remember a plain value or list; False for anything else.

        A list stands for its first member outside the temp folder.
        """
        value = expression.strip()
        name = name.casefold()
        self.values.pop(name, None)
        if "$" not in value and _LITERAL_LIST.match(value):
            members = [_unquote(v).strip(",") for v in re.findall(_VALUE, value.lstrip("@"))]
            members = [v for v in members if v] or [""]
            self.values[name] = next(
                (v for v in members if not in_temp_folder(v)), members[0]
            )
            return True
        if re.match(
            rf"[\"'(\[]*(?:Join-Path\s+(?:-Path\s+)?)?[\"'(]*{_TEMP}\b", value, re.I
        ):
            # ``$env:TEMP + '\x-' + $id``: somewhere in the temp folder.
            self.values[name] = f"{_TEMP}/unknown"
            return True
        return False

    def place(self, target: str) -> str | None:
        """*target* as seen from the call's folder, ``None`` when unknown."""
        if _is_absolute(target):
            return target
        if self.folder is None:
            return None
        return _join(self.folder, target) if self.folder else target


def _without_documents(text: str) -> str:
    return _HEREDOC.sub(r"\3", _HERE_STRING.sub("''", text))


def _script_targets(raw: str) -> list[str | None]:
    """Write targets of a program given on the command line or on stdin."""
    if not any(map(_INLINE.match, pipeline(raw))):
        return []
    named = [next(filter(None, m.groups())) for m in _SCRIPT_WRITE.finditer(raw)]
    if len(_SCRIPT_WRITES_SOMEWHERE.findall(raw)) > len(named) and not _SCRIPT_TEMP.search(raw):
        return [*named, None]
    return list(named)


def _stage_targets(
    stage: str,
    source: str,
    parse: Callable[[str], tuple[tuple[str, ...], bool]],
) -> list[str | None]:
    """Targets of one pipeline stage; *source* is the first stage before it."""
    stage = re.sub(r"^&\s*", "", _OPTION_VALUE.sub("", stage))
    plain = _outside_quotes(stage)
    if _PREVIEW.search(plain):
        return []
    found: list[str | None] = []
    if _CONTENT_HEAD.match(stage):
        target = _NAMED_TARGET.search(stage) or _FIRST_TARGET.match(stage)
        found = [_unquote(target.group(1))] if target else []
    else:
        # A wildcard still says which folder is written.
        text = re.sub(r"[*?]", "_", stage.replace("~", "/home/user"))
        found = list(parse(text)[0])
        for pattern in (_COMPILER_OUTPUT, _OUT_FILE):
            found += [_unquote(m.group(1)) for m in pattern.finditer(stage)]
    head = _WRITE_HEAD.match(stage)
    if head and not found and not re.search(r"\s[^\s-]", plain) and source:
        # ``Get-ChildItem X | Remove-Item`` acts on what the first stage lists.
        listed = _FIRST_TARGET.match(source) or _NAMED_TARGET.search(source)
        found = [_unquote(listed.group(1)) if listed else None]
    elif (
        head and (not found or (head.group(1) and "$" in plain[head.end() :]))
    ) or _TO_UNKNOWN_FILE.search(plain):
        found.append(None)
    if not found and _CHANGES_FOLDER_CONTENT.match(stage):
        found = ["."]
    return [None if t is None or re.search(r"[$%`]", t) else t for t in found if t != ""]


def write_targets(
    command: str,
    parse: Callable[[str], tuple[tuple[str, ...], bool]],
    _scope: _Scope | None = None,
) -> Iterator[str | None]:
    """Targets of every certain write, ``None`` for one whose place is unknown.

    *parse* reads the targets of one plain statement.
    """
    scope = _scope or _Scope()
    for raw, _ in split_statements(strip_comments(command)):
        nested = _NESTED_SHELL.match(raw)
        if nested and _literal_end(nested.group(1), 0) not in (None, -1):
            inside = nested.group(1)
            inside = inside[1 : _literal_end(inside, 0) - 1]
            yield from write_targets(inside, parse, scope.copy())
            continue
        loop = _LOOP.match(raw)
        if loop:
            scope.assign(
                loop.group(1) or loop.group(3),
                re.sub(r"(?<=\S)\s+(?=\S)", ",", scope.expand(loop.group(4)))
                if loop.group(3)
                else scope.expand(loop.group(2)),
            )
        inner = blocks(raw)
        if inner and re.match(r"^(if|switch|while|for)\b", raw, re.I):
            branches = [scope.copy() for _ in inner]
            for body, branch in zip(inner, branches):
                yield from write_targets(body, parse, branch)
            scope.join(branches)
            continue
        if inner and re.match(r"^(else|foreach|try|do)\b", raw, re.I):
            for body in inner:
                yield from write_targets(body, parse, scope)
            continue
        text = re.sub(r"^(?:then|do|else)\s+", "", _without_documents(raw).strip())
        sets_temp = _SETS_TEMP.match(text)
        if sets_temp:
            value = scope.expand(sets_temp.group(1) or sets_temp.group(2) or "")
            value = value.strip().replace("\\", "/")
            scope.temp = _unquote(value) if re.fullmatch(_VALUE, value) else "$unknown"
            continue
        assigned = _ASSIGNMENT.match(text)
        text = scope.expand(assigned.group(2) if assigned else text).replace("\\", "/")
        if assigned and scope.assign(assigned.group(1), text):
            continue
        moved = _CHANGE_FOLDER.match(text)
        if moved:
            if moved.group(1).casefold().startswith("pu"):
                scope.stack.append(scope.folder)
            target = _unquote(moved.group(2))
            scope.folder = None if "$" in target else scope.place(target)
            continue
        if re.match(r"^(popd|Pop-Location)\b", text, re.I):
            scope.folder = scope.stack.pop() if scope.stack else None
            continue
        folder = scope.folder
        elsewhere = _GIT_FOLDER.match(text)
        if elsewhere:
            target = _unquote(elsewhere.group(1))
            scope.folder = None if "$" in target else scope.place(target)
            text = f"git {text[elsewhere.end():]}"
        stages = pipeline(text)
        found = _script_targets(raw)
        for number, stage in enumerate(stages):
            if blocks(stage) and re.match(r"(?:ForEach-Object|foreach|%)\s*\{", stage, re.I):
                each = scope.copy()
                listed = _FIRST_TARGET.match(stages[0]) or _NAMED_TARGET.search(stages[0])
                source = stages[0] if _LITERAL_LIST.match(stages[0]) else (
                    listed.group(1) if listed else "$"
                )
                each.assign("_", source)
                for body in blocks(stage):
                    yield from write_targets(body, parse, each)
            else:
                found += _stage_targets(stage, stages[0] if number else "", parse)
        for target in found:
            yield None if target is None else scope.place(target)
        scope.folder = folder


def in_temp_folder(path: str) -> bool:
    """True for a path under the machine's temp folder as spelled here."""
    clean = posixpath.normpath(path.replace("\\", "/"))
    return clean == _TEMP or clean.startswith(f"{_TEMP}/")


def temp_folder_path(path: str, root: str) -> str:
    """*path* under :data:`_TEMP` as a real path, given the temp folder *root*."""
    clean = posixpath.normpath(path.replace("\\", "/"))
    return f"{root.rstrip('/')}{clean[len(_TEMP):]}"
