"""Finish lever: say which requested items already have recorded evidence.

Deterministic facts decide when the question is worth asking: the requested
outputs exist, nothing is failing, and the last product edit was followed by
a passing check.  One small semantic check then maps every requested item to a
changed file or a passed check.  Only a clean answer becomes a note, and the
note states evidence instead of telling the agent to stop.

The tracker reads files only through :class:`Workspace`, so sealed logs can be
replayed without a disk.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_SHELL = frozenset(
    {"pwsh", "bash", "shell", "powershell", "shell_command", "exec_command"}
)
_SHELL_COMMAND_KEYS = ("command", "cmd", "script")


def _shell_command(args: Mapping[str, Any]) -> str:
    """Extract a shell command string across native and Codex tool schemas."""
    for key in _SHELL_COMMAND_KEYS:
        value = args.get(key)
        if value is not None:
            text = str(value)
            if text.strip():
                return text
    return ""
_WRITE = frozenset(
    {
        "write",
        "edit",
        "apply_patch",
        "multiedit",
        "multi_edit",
        "notebookedit",
        "notebook_edit",
        "write_file",
        "edit_file",
    }
)
_MAX_FILES = 25
_MAX_FILE_BYTES = 400_000
_MAX_SCAN_ENTRIES = 60_000

#: Written by tools and builds, never the delivery itself.
_GENERATED = re.compile(
    r"(^|/)(node_modules|__pycache__|dist|coverage"
    r"|\.(cache|pytest_cache|ruff_cache|vite))/"
    r"|\.(log|pyc|png|jpe?g|tmp)$",
    re.I,
)
#: Folders an agent makes for its own checks.  Words that are also common
#: names of source folders only count at the top of the workspace.
_SCRATCH_DIR = re.compile(
    r"(^|/)(\.?(tmp|temp|scratch)([-_.\d][^/]*)?"
    r"|[._](shots?|preview|screens?|screenshots?|build)[^/]*)/"
    r"|^\.?(preview|screenshots?|shots?|cache|build|logs?|chrome|edge"
    r"|playwright)([-_.\d][^/]*)?/",
    re.I,
)
_SCRATCH_FILE = re.compile(
    r"(^|/)((tmp|temp|scratch)([-_.][^/]*)?"
    r"|_(?!_|app\.|document\.|layout\.|error\.)[^/]*|\.[^/]*)"
    r"\.(mjs|cjs|js|py|ps1|sh|html|ts|txt)$",
    re.I,
)
_CHECK_HELPER = re.compile(
    r"(^|/)(debug|check|verify|preview|capture|screenshot|shot|smoke|sim"
    r"|probe)([-_.][^/]*)?\.(mjs|cjs|js|py|ps1|sh|html|ts|txt)$",
    re.I,
)
_SOURCE_DIR = re.compile(
    r"(^|/)(src|app|apps|lib|libs|pkg|packages|pages|components|modules"
    r"|scripts|tests?|templates|cmd|internal)/",
    re.I,
)
_KEPT_DOTFILE = re.compile(
    r"(^|/)\.(gitignore|env[^/]*|gitattributes|editorconfig|eslintrc[^/]*"
    r"|prettierrc[^/]*|pre-commit-config\.yaml)$",
    re.I,
)
_LOCK_FILE = re.compile(
    r"(^|/)(package-lock\.json|pnpm-lock\.yaml|yarn\.lock|uv\.lock"
    r"|poetry\.lock|cargo\.lock|bun\.lockb?)$",
    re.I,
)

_STATIC = re.compile(
    r"\btsc\b|\beslint\b|\bvue-tsc\b"
    r"|\b(npm|pnpm|yarn|bun)\s+(run\s+|-[\w-]+\s+)*"
    r"(lint|build|typecheck|type-check|check|validate)\b"
    r"|\bvite\s+build\b|\b(ba)?sh(\.exe)?[\"']?\s+-n\b|py_compile|compileall"
    r"|node\s+--check|shellcheck|ParseFile|ParseInput|\bmypy\b|\bruff\b"
    r"|\bpyright\b|\bpre-commit\s+run"
    r"|\b(cargo|go|zig|dotnet|mvn|gradle|make|cmake)\s+"
    r"(check|vet|build|build-exe|build-obj|compile|clippy|fmt)"
    r"|ast\.parse|json\.load|ConvertFrom-Json|JSON\.parse"
    r"|\bdocker\s+compose\s+config",
    re.I,
)
_TEST = re.compile(
    r"\bpytest\b|\bunittest\b|\bvitest\b|\bjest\b"
    r"|\b(npm|pnpm|yarn|bun)\s+(run\s+|-[\w-]+\s+)*test|\bplaywright\s+test"
    r"|\b(cargo|go|zig|dotnet|mvn|gradle|make)\s+(\w+\s+)?test"
    r"|\bzig\s+run\b|--self-?test|\bassert\b|HTMLParser",
    re.I,
)
#: Asking a local server whether it answers shows it is up, not that it works.
_PROBE = re.compile(
    r"(\bcurl\b|Invoke-WebRequest|Invoke-RestMethod)[^\n]*"
    r"(localhost|127\.0\.0\.1)",
    re.I,
)
#: Searching for a tool's name does not run the tool.
_PARTS = re.compile(r"&&|\|\||[;\n]")
_LOOKUP = re.compile(
    r"^\s*(\$[\w:]+\s*=\s*)?[@(\s]*"
    r"(Select-String|Get-Content|Get-Command|Get-ChildItem|Get-Item|Test-Path"
    r"|where(\.exe)?|which|rg|grep|findstr|cat|type|ls|dir|echo|Write-Output"
    r"|git\s+(grep|log|show|diff|status))\b",
    re.I,
)
_RUN = re.compile(
    r"(?:^|[;&|\n]\s*)\s*(?:&\s*)?(?:uv\s+run\s+)?"
    r"(python3?|py|node|bash|sh|pwsh|powershell|deno|bun)(?:\.exe)?[\"']?\s+"
    r"(?:-(?!c\b|e\b|n\b|-eval|-check|-version|m\s+pip)[\w.-]+"
    r"(?:\s+(?:Bypass|utf8))?\s+)*"
    r"[\"']?([\w./\\:-]+\.(?:py|mjs|cjs|js|ts|sh|ps1)|-m\s+[\w.]+)",
    re.I,
)
_NOT_A_RUN = re.compile(
    r"pip\s+install|-m\s+pip|-m\s+venv|-m\s+http\.server"
)
_BROWSER = re.compile(r"--headless|--screenshot|playwright\s+screenshot", re.I)
_FAIL_TEXT = re.compile(
    r"Traceback \(most recent call last\)|\bFAILED\b|\bFAIL\b(?!\s*[:=]?\s*0)"
    r"|AssertionError|SyntaxError|error TS\d+|npm error|npm ERR!"
    r"|not recognized as an internal|✖ \d+ problem"
    r"|\b[1-9]\d* (?:failed|errors?)\b|unexpected EOF|ParserError"
    r"|未通过|失败 [1-9]",
    re.I,
)
_EXIT = re.compile(
    r"\[exit code: (-?\d+)\]|\bexit(?:code)?[ =:]+(-?\d+)\b", re.I
)
_BACKGROUND = re.compile(
    r"still running after|moved to background job|started background job", re.I
)
_PACKAGING = re.compile(
    r"Compress-Archive|\btar(\.exe)?[\"']?\s+-?\w*c\w*f|\bzip(\.exe)?\s+-"
    r"|make_archive|ZipFile\([^)]*[\"']w|\bdocker\s+save\b",
    re.I,
)
_CREATED = re.compile(r"^\s*(Created file|File created)", re.I | re.M)

_QUOTED_COMMAND = re.compile(
    r"[`'\"“]((?:uv|npm|pnpm|yarn|npx|bun|pytest|python3?|node|make|cargo|go"
    r"|zig|dotnet|mvn|gradle|pre-commit|docker)\s[^`'\"”\n]{2,80})[`'\"”]",
    re.I,
)
_NAMED_PATH = re.compile(
    r"(?<![\w/@.])((?:[\w.\-]+/)*[\w\-.]+\."
    r"(?:md|json|ya?ml|toml|csv|jsonl|txt|html|css|py|tsx?|jsx?|vue|sh|ps1|sql"
    r"|zig|c|h|go|rs|java))\b"
    r"|(?<![\w/])((?:[\w\-]+/){1,6})(?=[\s`，。、—\-)]|$)"
)
_OUTPUT_VERB = re.compile(
    r"(save|output|creat|writ|generat|produc|deliver|put|store)\w*[^.\n]{0,40}$"
    r"|(交付|输出|生成|写入|写到|产出|保存|追加|记录进|在)[^。\n]{0,12}$",
    re.I,
)
_LIST_ITEM = re.compile(r"(^|\n)\s*(?:[-*]|\d+[.、)])\s*[`*]*$")

SEMANTIC_PROMPT = """\
You check whether a coding request is fully delivered. You see the request, \
the files changed with an outline of each, and the checks that ran.
List every separate thing the request asks for, at most 8 items, in the order \
given. Count explicit limits, counts and named files or commands as items. Do \
not add items the user did not ask for: tests, README, styling polish and \
further ideas are not items.
For each item give a status:
- "met": a listed file or check shows it. Quote that file or check in \
"evidence".
- "missing": no listed file or check could contain it.
- "unclear": a file could contain it, but nothing listed shows it.
Return JSON only:
{"items":[{"need":"<max 8 words>","status":"met|missing|unclear",\
"evidence":"<file or check, max 10 words>"}]}
"""


def is_product_file(
    path: str, named: Iterable[str] = (), *, existed: bool = False
) -> bool:
    """False for build output, captures and throwaway helper scripts.

    A file that was there before the session is never a throwaway helper,
    whatever it is called.
    """
    if not path:
        return False
    if path in named or _KEPT_DOTFILE.search(path):
        return True
    if _GENERATED.search(path):
        return False
    return existed or not (
        _SCRATCH_DIR.search(path)
        or _SCRATCH_FILE.search(path)
        or (_CHECK_HELPER.search(path) and not _SOURCE_DIR.search(path))
    )


def only_looks_up(command: str) -> bool:
    """True when every part of a shell command searches, lists or prints."""
    parts = [part for part in _PARTS.split(command) if part.strip()]
    return bool(parts) and all(_LOOKUP.match(part) for part in parts)


def classify_check(
    tool: str, args: Mapping[str, Any], output: str, success: bool
) -> tuple[str | None, bool]:
    """Return ``(behavior|static|view|None, passed)`` for one tool call.

    A command still running in the background and a command that only makes
    a capture are not checks.
    """
    if tool == "read_image":
        return "view", success
    if tool not in _SHELL or _BACKGROUND.search(output):
        return None, False
    command = "\n".join(
        part
        for part in _PARTS.split(_shell_command(args))
        if not _LOOKUP.match(part)
    )
    if _TEST.search(command):
        kind = "behavior"
    elif _BROWSER.search(command):
        return None, False
    elif _RUN.search(command) and not _NOT_A_RUN.search(command):
        kind = "behavior"
    elif _STATIC.search(command) or _PROBE.search(command):
        kind = "static"
    else:
        return None, False
    passed = (
        success
        and not _FAIL_TEXT.search(output)
        and all((a or b) in ("0", "") for a, b in _EXIT.findall(output))
    )
    return kind, passed


def named_outputs(request: str) -> frozenset[str]:
    """Paths the request asks for: list items, or right after an output verb."""
    found: set[str] = set()
    for match in _NAMED_PATH.finditer(request):
        path = match.group(1) or match.group(2)
        before = request[max(0, match.start() - 60) : match.start()]
        if path.startswith(("http", "www")) or not re.search(r"[A-Za-z]", path):
            continue
        if _LIST_ITEM.search(before) or _OUTPUT_VERB.search(before):
            found.add(path.removeprefix("./"))
    return frozenset(found)


def _clean_items(items: Iterable[str], limit: int) -> tuple[str, ...]:
    """Clean checklist items, drop duplicates case-insensitively, keep *limit*."""
    kept: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = " ".join(str(item or "").split()).replace("?", "").strip()[:80]
        if not clean or clean.casefold() in seen:
            continue
        seen.add(clean.casefold())
        kept.append(clean)
        if len(kept) >= limit:
            break
    return tuple(kept)


class Workspace:
    """Disk access for the tracker, limited to one workspace folder."""

    def __init__(self, root: str | os.PathLike[str]) -> None:
        self._root = Path(root)

    def read(self, path: str) -> str:
        try:
            data = (self._root / path).read_bytes()[:_MAX_FILE_BYTES]
        except OSError:
            return ""
        return data.decode("utf-8", errors="replace")

    def exists(self, path: str) -> bool:
        target = self._root / path
        try:
            return any(target.iterdir()) if path.endswith("/") else target.is_file()
        except OSError:
            return False

    def changes(
        self, named: Iterable[str], since: float
    ) -> list[tuple[str, float, float]]:
        """``(path, created_at, modified_at)`` of every product file."""
        found: list[tuple[str, float, float]] = []
        stack, seen = [""], 0
        while stack:
            folder = stack.pop()
            try:
                entries = list(os.scandir(self._root / folder))
            except OSError:
                continue
            for entry in entries:
                seen += 1
                if seen > _MAX_SCAN_ENTRIES:
                    return found
                path = f"{folder}{entry.name}"
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name != ".git" and not _GENERATED.search(
                            f"{path}/"
                        ):
                            stack.append(f"{path}/")
                    elif not _LOCK_FILE.search(path):
                        stat = entry.stat(follow_symlinks=False)
                        created = getattr(stat, "st_birthtime", stat.st_mtime)
                        if is_product_file(path, named, existed=created < since):
                            found.append((path, created, stat.st_mtime))
                except OSError:
                    continue
        return found


class FinishTracker:
    """Decides from recorded calls when the delivery check is worth asking."""

    def __init__(
        self,
        *,
        max_semantic: int = 2,
        clock=time.time,
        compact_v30: bool = False,
    ) -> None:
        self._max_semantic = max_semantic
        self._clock = clock
        self._compact_v30 = compact_v30
        self._started_at = clock()
        self.request = ""
        self.named: frozenset[str] = frozenset()
        self._commands: list[str] = []
        self.root = ""
        self.workspace: Workspace | None = None
        self.batch_ends: list[float] = []
        self.files: dict[str, int] = {}
        #: New files made by commands, such as data a script wrote.
        self.produced: dict[str, int] = {}
        self.created: set[str] = set()
        self._helpers: set[str] = set()
        self._deleted: set[str] = set()
        #: ``(batch, kind, passed, label, command)`` in call order.
        self.checks: list[tuple[int, str, bool, str, str]] = []
        self._batch_failed: list[bool] = []
        self.last_edit = -1
        self.todo: list[tuple[str, str]] = []
        self._semantic_used = 0
        self._asked_for_edit: object = None
        #: How many steps there were when the last question was asked.
        self._asked_at = 0
        self.settled = False
        #: V29: items listed in the request checklist.
        self.checklist_items: tuple[str, ...] = ()
        #: V29: items the last semantic answer marked as missing.
        self.last_missing_items: tuple[str, ...] = ()

    # -- facts --------------------------------------------------------------

    def set_checklist(self, items: Iterable[str]) -> None:
        """V29: remember the request's checklist items, cleaned and bounded."""
        self.checklist_items = _clean_items(items, 8)

    def record_missing(self, items: Iterable[str]) -> None:
        """V29: remember the checklist items reported missing."""
        self.last_missing_items = _clean_items(items, 6)

    def reset_checklist(self) -> None:
        """V29: forget the checklist and any missing-item verdict."""
        self.checklist_items = ()
        self.last_missing_items = ()

    def reset_for_new_request(self, *, request: str = "") -> None:
        """Clear all per-request evidence so a new user turn starts clean.

        Session-level workspace settings (``root``, ``workspace``,
        ``_max_semantic``, ``_clock``, ``_compact_v30``) are preserved.
        """
        self._started_at = self._clock()
        self.request = ""
        self.named = frozenset()
        self._commands = []
        self.batch_ends = []
        self.files = {}
        self.produced = {}
        self.created = set()
        self._helpers = set()
        self._deleted = set()
        self.checks = []
        self._batch_failed = []
        self.last_edit = -1
        self.todo = []
        self._semantic_used = 0
        self._asked_for_edit = None
        self._asked_at = 0
        self.settled = False
        self.checklist_items = ()
        self.last_missing_items = ()
        if request:
            self.set_request(request)

    def set_request(self, request: str) -> None:
        if self.request or not request.strip():
            return
        self.request = request
        self.named = named_outputs(request)
        self._commands = [
            re.sub(r"^(uv run|npx)\s+", "", match.group(1).strip())
            for match in _QUOTED_COMMAND.finditer(request)
        ]

    def set_root(self, root: str | None) -> None:
        if root and not self.root:
            self.root = root.replace("\\", "/").rstrip("/")
            self.workspace = Workspace(root)

    def observe(
        self,
        batch: int,
        tool: str,
        args: Mapping[str, Any],
        output: str,
        success: bool,
        started_after: int | None = None,
    ) -> None:
        """*started_after*: how many results were in when this call started."""
        self._note_order(started_after)
        while len(self.batch_ends) <= batch:
            self.batch_ends.append(self._clock())
            self._batch_failed.append(False)
        self.batch_ends[batch] = self._clock()
        if success:
            for path, how in self._written(tool, args, output):
                self._note_edit(path, how, batch)
        if tool in _SHELL and _PACKAGING.search(_shell_command(args)):
            self._edited(batch)
        failed = self._record_check(batch, tool, args, output, success)
        if not success or failed:
            self._batch_failed[batch] = True
        if tool == "todo_write" and isinstance(args.get("todos"), list):
            self.todo = [
                (str(item.get("status")), str(item.get("content")))
                for item in args["todos"]
                if isinstance(item, Mapping)
            ]

    def _note_order(self, started_after: int | None) -> None:
        """Order inside one step; only the V27 tracker uses it."""

    def _edited(self, batch: int) -> None:
        self.last_edit = max(self.last_edit, batch)
        self.last_missing_items = ()

    def _record_check(
        self,
        batch: int,
        tool: str,
        args: Mapping[str, Any],
        output: str,
        success: bool,
    ) -> bool:
        """Note what this call checked; True when a check failed."""
        kind, passed = classify_check(tool, args, output, success)
        if kind:
            command = _shell_command(args)
            label = str(args.get("description") or args.get("file_path") or command)
            self.checks.append((batch, kind, passed, label[:90], command))
        return bool(kind) and not passed

    def _relative(self, path: str) -> str | None:
        path = path.strip().replace("\\", "/")
        if re.match(r"^([A-Za-z]:)?/|^~", path):
            root = f"{self.root}/".casefold()
            if not self.root or not path.casefold().startswith(root):
                return None
            path = path[len(root) :]
        return re.sub(r"^(\./)+", "", path)

    def _written(
        self, tool: str, args: Mapping[str, Any], output: str
    ) -> list[tuple[str, str]]:
        """``(relative path, added|changed|deleted)`` for the file tools."""
        norm = tool.lower()
        if norm == "apply_patch":
            text = str(args.get("input") or args.get("patch") or "")
            found = re.findall(
                r"^\*\*\* (Add|Update|Delete) File: (.+)$", text, re.M
            )
            how = {"Add": "added", "Update": "changed", "Delete": "deleted"}
            pairs = [(path, how[op]) for op, path in found]
        elif norm in _WRITE:
            path = (
                args.get("file_path")
                or args.get("notebook_path")
                or args.get("path")
                or ""
            )
            made = norm in ("write", "write_file") and _CREATED.search(output)
            pairs = [(str(path), "added" if made else "changed")]
        else:
            return []
        relative = [(self._relative(path), how) for path, how in pairs]
        return [(path, how) for path, how in relative if path]

    def _note_edit(self, path: str, how: str, batch: int) -> None:
        if how == "added" and path in self._deleted:
            how = "changed"  # replaced in place, so not a new file
        existed = how != "added" and path not in self._helpers
        if not is_product_file(path, self.named, existed=existed):
            self._helpers.add(path)
            return
        self._edited(batch)
        if how == "deleted":
            self.files.pop(path, None)
            if path in self.created:
                self.created.discard(path)
            else:
                self._deleted.add(path)
            return
        if how == "added":
            self.created.add(path)
        self.files[path] = max(self.files.get(path, -1), batch)

    # -- readiness ----------------------------------------------------------

    def blocked_by(self) -> str | None:
        """First unmet condition, or ``None`` when the check is worth asking."""
        reason = self._blocked_by_calls()
        if reason is None and self._absorb_disk_changes():
            reason = self._blocked_by_calls()
        # Files a command made (a copied template, say) are only a delivery by
        # themselves when the request named what to produce.
        if reason is None and not (self.files or (self.produced and self.named)):
            reason = "no_product_edit"
        if reason is None and not self._named_outputs_exist():
            reason = "named_output_missing"
        if reason is None and self._orphan_modules():
            reason = "new_module_not_used"
        return reason

    def _blocked_by_calls(self) -> str | None:
        if self.settled:
            return "settled"
        if self._batch_failed and self._batch_failed[-1]:
            return "recent_error"
        for kind in ("behavior", "static"):
            # A later pass of another kind says nothing about this failure.
            if any(c[1] == kind for c in self.checks) and self._open_failure(kind):
                return "failed_check_open"
        after = self.checks_after_edit()
        for command in self._commands:
            if not any(command in c[4] for c in after):
                return "named_command_not_passed"
        if not after:
            return "no_check_after_edit"
        if self._question_spent():
            return "semantic_budget"
        if self._asked_for_edit == self._version():
            return "already_asked"
        return None

    def _question_spent(self) -> bool:
        return self._semantic_used >= self._max_semantic

    def _version(self) -> object:
        """What an answer is about: the product files after their last edit."""
        return self.last_edit

    def _open_failure(self, kind: str) -> bool:
        return not [c[2] for c in self.checks if c[1] == kind][-1]

    def checks_after_edit(self) -> list[tuple[int, str, bool, str, str]]:
        return [c for c in self.checks if c[0] > self.last_edit and c[2]]

    def post_pass_redundant_check_streak(self) -> int:
        """Count consecutive passing checks after the last edit, guards green."""
        if self._batch_failed and self._batch_failed[-1]:
            return 0
        if any(
            any(c[1] == kind for c in self.checks) and self._open_failure(kind)
            for kind in ("behavior", "static")
        ):
            return 0
        if not (self.files or (self.produced and self.named)):
            return 0
        if not self._named_outputs_exist() or self._orphan_modules():
            return 0
        streak = 0
        for check in reversed(self.checks):
            if check[0] <= self.last_edit:
                break
            if not check[2]:
                break
            streak += 1
        return streak

    def files_on_disk(self) -> bool:
        """True when any product file was made or changed in this session."""
        return self.workspace is not None and any(
            modified >= self._started_at
            for _, _, modified in self.workspace.changes(
                self.named, self._started_at
            )
        )

    def _absorb_disk_changes(self) -> bool:
        """Count product files changed by commands as edits of their batch."""
        if self.workspace is None:
            return False
        found = False
        for path, created, modified in self.workspace.changes(
            self.named, self._started_at
        ):
            by_tool = path in self.files
            when = (
                modified
                if by_tool or created < self._started_at
                else self._produced_at(path, created, modified)
            )
            if when < self._started_at:
                continue
            batch = next(
                (i for i, end in enumerate(self.batch_ends) if when <= end + 0.5),
                len(self.batch_ends) - 1,
            )
            known = self.produced if created >= self._started_at and not by_tool else self.files
            if batch > known.get(path, -1):
                self._edited(batch)
                known[path] = batch
                found = True
        return found

    def _produced_at(self, path: str, created: float, modified: float) -> float:
        """A file a command made counts once, when it first appears; the same
        command rerun as a check only rewrites it."""
        return created

    def _named_outputs_exist(self) -> bool:
        if self.workspace is None:
            return not self.named
        return all(
            self.workspace.exists(name)
            or any(
                path.endswith(f"/{name}") and self.workspace.exists(path)
                for path in (*self.files, *self.produced)
            )
            for name in self.named
        )

    def _orphan_modules(self) -> list[str]:
        """New JS/TS modules with exports that no other changed file names."""
        modules = [
            path
            for path in self.created & set(self.files)
            if re.search(r"\.(m?[jt]sx?|vue)$", path)
        ]
        if not modules:
            return []
        texts = {path: self._read(path) for path in self.files}
        return [
            path
            for path in modules
            if re.search(r"^export |module\.exports", texts[path], re.M)
            and not any(
                re.sub(r"\.\w+$", "", path.rsplit("/", 1)[-1]) in text
                for other, text in texts.items()
                if other != path
            )
        ]

    def _read(self, path: str) -> str:
        return self.workspace.read(path) if self.workspace else ""

    # -- semantic check -----------------------------------------------------

    def record_answer(self, passed: bool) -> None:
        """One answer per version of the product files."""
        self._semantic_used += 1
        self._asked_at = len(self.batch_ends)
        self._asked_for_edit = self._version()
        self.settled = passed
        if passed:
            self.last_missing_items = ()

    def reopen(self) -> None:
        """The note was withdrawn before the model saw it."""
        self.settled = False
        self._asked_for_edit = None

    def prompt(self) -> str:
        request = self.request.strip()
        if len(request) > 6000:
            request = f"{request[:4000]}\n[...]\n{request[-2000:]}"
        lines = [self._prompt_header(), "## Request", request]
        if self.checklist_items:
            lines.append("## Request checklist (evaluate these exact items)")
            lines += [f"- {item}" for item in self.checklist_items]
        lines.append("## Files changed (final state)")
        order = sorted(self.files, key=lambda path: -self.files[path])
        for path in order[:_MAX_FILES]:
            text = self._read(path)
            state = "new" if path in self.created else "modified"
            lines.append(
                f"- {path} | {state} | {text.count(chr(10)) + 1} lines | "
                f"last edit step {self.files[path] + 1} | {_outline(path, text)}"
            )
        if self.produced:
            made = ", ".join(sorted(self.produced)[:15])
            lines.append(f"- produced by commands: {made}")
        lines.append(f"## Checks after the last edit (step {self.last_edit + 1})")
        lines += self._check_rows()
        if self.todo:
            lines.append("## Agent todo list")
            lines += [f"- [{status}] {content}" for status, content in self.todo]
        return "\n".join(lines)

    def _prompt_header(self) -> str:
        return SEMANTIC_PROMPT

    def _check_rows(self) -> list[str]:
        rows = [
            f"- step {c[0] + 1} | {c[1]} | {'pass' if c[2] else 'fail'} | {c[3]}"
            for c in self.checks
        ]
        later = [r for r, c in zip(rows, self.checks) if c[0] > self.last_edit]
        earlier = [r for r, c in zip(rows, self.checks) if c[0] <= self.last_edit]
        return later + (["## Earlier checks", *earlier[-6:]] if earlier else [])

    def compact_message(self, items: list[tuple[str, str, str]]) -> str:
        checks = "; ".join(
            dict.fromkeys(c[3] for c in self.checks_after_edit())
        )[:80]
        unclear = [need for need, st, _ in items if st == "unclear"]
        if not checks:
            return (
                "No passing check recorded since last edit. Run one relevant "
                "check or note what remains unverified."
            )
        if unclear:
            return (
                f"Passed: {checks}. Unverified: {'; '.join(unclear)[:60]}. "
                "Summarize results concisely and note what is unverified."
            )
        return (
            f"Passed: {checks}. Checks pass; summarize the changes and finish "
            "concisely."
        )

    def message(self, items: list[tuple[str, str, str]]) -> str:
        if self._compact_v30:
            return self.compact_message(items)
        met = "; ".join(need for need, st, _ in items if st == "met")
        unclear = "; ".join(need for need, st, _ in items if st == "unclear")
        checks = "; ".join(
            dict.fromkeys(c[3] for c in self.checks_after_edit())
        )[:160]
        return (
            f"Everything requested is in place: {met}. "
            + (f"No recorded check shows: {unclear}. " if unclear else "")
            + f"Passed since the last edit: {checks}. "
            "The work is ready for the final answer."
        )


def _outline(path: str, text: str) -> str:
    if re.search(r"\.(md|txt)$", path):
        names = re.findall(r"^#{1,3}\s+(.{2,60})$", text, re.M)
    elif path.endswith(".html"):
        names = re.findall(r"<h[1-3][^>]*>([^<]{2,60})", text)
    else:
        names = re.findall(
            r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?"
            r"(?:function|class|def|const|fn|pub fn)\s+([\w]+)",
            text,
            re.M,
        )
    return "; ".join(dict.fromkeys(name.strip() for name in names))[:220]


def parse_items(raw: str) -> dict[str, Any]:
    """Validate the semantic answer; raises ``ValueError`` when malformed."""
    match = re.search(r"\{.*\}", raw or "", re.S)
    if match is None:
        raise ValueError("no JSON object")
    rows = json.loads(match.group(0)).get("items")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 12:
        raise ValueError("items is not a list of 1 to 12")
    items: list[tuple[str, str, str]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("item is not an object")
        status = row.get("status")
        need, evidence = (
            " ".join(str(row.get(key) or "").split()).replace("?", "")[:80]
            for key in ("need", "evidence")
        )
        if status not in ("met", "missing", "unclear") or not need:
            raise ValueError("bad item")
        items.append((need, status, evidence))
    return {"items": items}


def delivered(items: list[tuple[str, str, str]]) -> bool:
    """Nothing missing, at most one item unshown, evidence for the rest."""
    states = [status for _, status, _ in items]
    return (
        "met" in states
        and "missing" not in states
        and states.count("unclear") <= 1
        and all(evidence for _, status, evidence in items if status == "met")
    )
