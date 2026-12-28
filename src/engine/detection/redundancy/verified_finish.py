"""Finish lever for V26: the note only claims what a check's own output shows.

Same trigger facts as :class:`FinishTracker`.  Two things differ: a check is
judged from its own exit code or result line instead of the exit code of the
whole command, and the note lists the checks that passed and how the review
matched the requested items to them.  It never says that everything is done:
the program cannot tell whether the review saw every item or matched it well.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from src.engine.detection.redundancy.check_evidence import check_results
from src.engine.detection.redundancy.staged_finish import (
    _RUN,
    _STATIC,
    _TEST,
    SEMANTIC_PROMPT,
    FinishTracker,
    parse_items,
)

_PROMPT = SEMANTIC_PROMPT.replace(
    "Return JSON only:",
    'Also give "check": the number N of the check [CN] whose passing result shows '
    "that this very item works, or 0. A lint, type, syntax or build check shows "
    "only itself, never that a feature works.\nReturn JSON only:",
).replace('10 words>"}]}', '10 words>","check":<N or 0>}]}')
#: V29: when the request carries a checklist, evaluate each listed item.
_PROMPT_WITH_CHECKLIST = _PROMPT.replace(
    "List every separate thing the request asks for, at most 8 items, in the "
    "order given. Count explicit limits, counts and named files or commands as "
    "items. Do not add items the user did not ask for: tests, README, styling "
    "polish and further ideas are not items.",
    "The request carries a checklist. Evaluate each listed checklist item in "
    "order, plus any explicit missing constraint in the request, at most 8 items "
    "total. Do not add items the user did not ask for: tests, README, styling "
    "polish and further ideas are not items.",
)
#: The item itself asks for a lint, type or build check.  "Build a form" and
#: "a new item type" do not.
_ABOUT_STATIC = re.compile(
    r"\blint(?:s|er|ing)?\b|\bcompil(?:e|es|ing|ation)\b|\bsyntax\b"
    r"|\btype[- ]?check\w*|\btype errors?\b|\bbuilds? (?:pass|succeed|work|command)"
    r"|\b(?:npm|pnpm|yarn|bun|cargo|go|zig|dotnet)\s+(?:run\s+)?build\b"
    r"|\b(?:production|clean|successful) build\b"
    r"|构建(?:通过|成功|命令)|编译|语法|类型检查",
    re.I,
)
#: One failing check of these is settled by a later pass of the same kind of
#: tool, however it was started.
_TOOLS = (
    ("python test", re.compile(r"\bpytest\b|\bunittest\b", re.I)),
    (
        "js test",
        re.compile(
            r"\bvitest\b|\bjest\b|\bplaywright\s+test"
            r"|\b(?:npm|pnpm|yarn|bun)\b.*\btest",
            re.I,
        ),
    ),
    ("lint", re.compile(r"lint\b|\bruff\b|\bpre-commit\b|shellcheck", re.I)),
    ("types", re.compile(r"\btsc\b|type-?check|\bmypy\b|\bpyright\b", re.I)),
    ("build", re.compile(r"\bbuild|\bcompile", re.I)),
)
#: Files whose rewriting is an edit even when a command created them.  Data and
#: pages that a program generates are rewritten each time it runs.
_SOURCE_FILE = re.compile(
    r"\.(?:py|[mc]?[jt]s|[jt]sx|vue|svelte|css|scss|go|rs|zig|c|h|cc|cpp|hpp|java|kt"
    r"|rb|php|cs|sh|ps1|sql)$",
    re.I,
)


#: Fixed sentences of the note.
FINISH_TEXTS = {
    "none": "No check has a passing result since the last edit. {note}",
    "name": "{note} Name these checks in the final answer.",
    "cover": (
        "{note} Cover the items without a matching check with one short "
        "command if that is possible here, and list the rest as unverified in "
        "the final answer."
    ),
    # V27: the user ruled out running something.
    "list": (
        "{note} List the items without a matching check as unverified in the "
        "final answer."
    ),
}
#: Labels of the facts in the note.
FINISH_LABELS = {
    "passed": "Passed since the last edit",
    "ran": "Ran with exit 0 but stated no result",
    "unshown": "No result established for",
    "opened": "Images opened",
    "matched": "Requested items matched to `{check}`",
    "unmatched": "Matched to the changed files only",
    "unseen": "Not matched to any file or check",
}
#: V30 opt-in concise finish templates (kept separate so V24-V29 digests are unchanged).
COMPACT_FINISH_TEXTS = {
    "none": (
        "No passing check since last edit.{note} "
        "Run one relevant check or note what is unverified."
    ),
    "pass": (
        "Passed: {passed}. "
        "Summarize the changes and finish without redundant re-checks."
    ),
    "cover": (
        "{note} Cover unverified items with one short check if allowed, "
        "or list them as unverified."
    ),
    "list": "{note} List unverified items clearly in the final answer.",
}
#: An item that asks for a command to be run.
_ASKS_TO_RUN = re.compile(
    r"^(?:please\s+)?(?:re-?run|run|execute|invoke|start|launch)\b[^.\n]*"
    r"\b(?:test|tests|build|lint|check|checks|pytest|vitest|jest|tsc|eslint"
    r"|npm|pnpm|yarn|bun|mypy|ruff|cargo|make|command|commands|script|scripts)\b"
    r"|\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:test|build|lint|check|typecheck|type-check)\b"
    r"|\b(?:pytest|vitest|jest|playwright\s+test|tsc|eslint|mypy|ruff)\b",
    re.I,
)
#: Words that would turn a quoted piece of a request into an order to give up,
#: or into a rhetorical question.
_CALLS_OFF = re.compile(
    r"\bstop|\bhalt|\bcease|\babort|\bquit\b|\bskip\b|\?|？|停"
    r"|\b(?:do not|don't|no need to|never)\s+(?:re-?\w+|repeat|continue|verify|check|test)\b"
    r"|\bwhy\s+(?:not|re-?\w+|repeat|keep|again|bother|would|do\s+you)\b"
    r"|(?:不要|别|不用|无需)再|何必|为什么(?:还|要|再)",
    re.I,
)


def quotable(text: str, instead: str = "") -> str:
    """*text*, or *instead* when a note may not repeat it."""
    return instead if _CALLS_OFF.search(text) else text


def _tool(command: str) -> str | None:
    """The kind of check tool, ``None`` for a script written for the occasion."""
    known = _TEST.search(command) or _STATIC.search(command)
    if _RUN.search(command) and not known:
        return None
    for name, pattern in _TOOLS:
        if pattern.search(command):
            return name
    return " ".join(known.group(0).split()).casefold() if known else None


def parse_checked_items(raw: str) -> dict[str, Any]:
    """:func:`parse_items` plus the check number each item points to."""
    items = [
        (need.replace("？", ""), status, evidence)
        for need, status, evidence in parse_items(raw)["items"]
    ]
    rows = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))["items"]
    numbers = [row.get("check") for row in rows]
    return {
        "items": items,
        "checks": [n if type(n) is int and n > 0 else 0 for n in numbers],
    }


class _Failure(NamedTuple):
    batch: int
    kind: str
    tool: str | None
    shared: bool
    #: Call order (started_after) of the failing call.
    order: int = -1


def _listed(values: list[str]) -> str:
    return "; ".join(dict.fromkeys(values))


def _compact_list(values: list[str], limit: int = 50) -> str:
    """Deduplicate values and keep them within *limit* characters."""
    unique = list(dict.fromkeys(value for value in values if value))
    if not unique:
        return ""
    joined = "; ".join(unique)
    if len(joined) <= limit:
        return joined
    if len(unique[0]) > limit:
        return unique[0][: limit - 1] + "…"
    kept: list[str] = []
    size = 0
    for index, value in enumerate(unique):
        cost = len(value) + (2 if kept else 0)
        more = len(unique) - index - 1
        suffix = f" (+{more} more)" if more else ""
        if kept and size + cost + len(suffix) > limit:
            return "; ".join(kept) + f" (+{len(unique) - len(kept)} more)"
        kept.append(value)
        size += cost
    return "; ".join(kept)


class VerifiedFinishTracker(FinishTracker):
    def __init__(
        self,
        *,
        separate: bool = False,
        compact_v30: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(compact_v30=compact_v30, **kwargs)
        #: V27: order inside a step, checks of one command told apart.
        self._separate = separate
        #: V27: the user ruled out running something.
        self.runs_banned = False
        #: V27: the step's call count is known (set by the lever engine).
        self.whole_step = True
        #: V27: extra predicate for items the note may not ask for.
        self.item_forbidden: Callable[[str], bool] | None = None
        #: V27: delivery id -> version of the note it carried.
        self._delivered: dict[str, object] = {}
        self._visible: set[str] = set()
        #: Results so far, the one of the last edit, and for each entry of
        #: ``checks`` how many were in when that check started.
        self._results = 0
        self._started_after = 0
        self._edit_result = 0
        self._check_starts: list[int] = []
        #: When each recorded check and unshown result arrived.
        self._check_times: list[float] = []
        self._unshown_times: list[float] = []
        #: Latest disk rewrite found in this session.
        self._stale_at: float | None = None
        #: Last disk modification time absorbed for each path.
        self._disk_seen: dict[str, float] = {}
        #: Positions in ``checks`` of scripts that ended with exit 0 without
        #: stating a result.
        self._ran: set[int] = set()
        #: ``(batch, label, start)`` of checks whose result the output does not show.
        self._unshown: list[tuple[int, str, int]] = []
        #: Failures not settled yet, by check label.
        self._failing: dict[str, _Failure] = {}

    def reset_for_new_request(self, *, request: str = "") -> None:
        """Clear all per-request verification state for a new user turn.

        Preserves ``_separate``, ``runs_banned``, ``item_forbidden``, and
        session-level workspace settings preserved by :class:`FinishTracker`.
        """
        super().reset_for_new_request(request=request)
        self.whole_step = True
        self._delivered = {}
        self._visible = set()
        self._results = 0
        self._started_after = 0
        self._edit_result = 0
        self._check_starts = []
        self._check_times = []
        self._unshown_times = []
        self._stale_at = None
        self._disk_seen = {}
        self._ran = set()
        self._unshown = []
        self._failing = {}

    def _note_order(self, started_after: int | None) -> None:
        # Without a recorded start, the results came in the order of the calls.
        self._started_after = self._results if started_after is None else started_after
        self._results += 1

    def _reopen_version(self, batch: int) -> None:
        """A new file version: settle again, and restart the question back-off."""
        self.last_edit = max(self.last_edit, batch)
        self.settled = False
        self._semantic_used = 0
        self._asked_at = len(self.batch_ends)
        self._asked_for_edit = None
        self.last_missing_items = ()

    def _edited(self, batch: int) -> None:
        super()._edited(batch)
        self._edit_result = self._results
        if self._separate:
            self.settled = False  # the note was about the files as they were
            self._reopen_version(batch)

    def _question_spent(self) -> bool:
        """V27: no cap, each question waits twice as long; V30 caps wait at 4 steps."""
        if not self._separate:
            return super()._question_spent()
        waited = len(self.batch_ends) - self._asked_at
        backoff = (
            min(4, 2**self._semantic_used)
            if self._compact_v30
            else 2**self._semantic_used
        )
        return bool(self._semantic_used) and waited < backoff

    def _version(self) -> object:
        """V27: checks that passed since then are new evidence, too."""
        if not self._separate:
            return super()._version()
        return self.last_edit, len(self._after_edit()[0])

    def _since_edit(self, batch: int, start: int) -> bool:
        """After the last edit: a later step, or later in the same step (V27)."""
        if not self._separate:
            return batch > self.last_edit
        return batch >= self.last_edit and start >= self._edit_result

    def _stale(self, when: float) -> bool:
        return (
            self._separate
            and self._stale_at is not None
            and when <= self._stale_at
        )

    def checks_after_edit(self) -> list[tuple[int, str, bool, str, str]]:
        return [
            c
            for index, (c, start) in enumerate(zip(self.checks, self._check_starts))
            if self._since_edit(c[0], start)
            and c[2]
            and not self._stale(self._check_times[index])
        ]

    def _record_check(
        self,
        batch: int,
        tool: str,
        args: Mapping[str, Any],
        output: str,
        success: bool,
    ) -> bool:
        if tool == "read_image":
            name = re.split(r"[\\/]", str(args.get("file_path") or "image"))[-1]
            self.checks.append((batch, "view", success, name[:90], ""))
            self._check_starts.append(self._started_after)
            self._check_times.append(self._clock())
            return not success
        results = check_results(
            tool, args, output, success, separate=self._separate
        )
        # A failure text in a call with several checks is held against each of
        # them, so a clean rerun is enough to drop it.
        shared = len(results) > 1 and all(r.status == "fail" for r in results)
        order = self._started_after
        if self._separate and results and not success and not any(
            r.status == "fail" for r in results
        ):
            # Something else in the command failed; none of these checks did.
            last = results[-1]
            self._failing[f"after {last.label}"] = _Failure(
                batch, last.kind, None, False, order
            )
        for kind, status, label, command in results:
            check_tool = _tool(command)
            if status == "fail":
                self._failing[label] = _Failure(batch, kind, check_tool, shared, order)
            else:
                self._settle(batch, kind, status, label, check_tool, order)
            if status == "unproven":
                self._unshown.append((batch, label, self._started_after))
                self._unshown_times.append(self._clock())
                continue
            now = self._clock()
            if status == "ran":
                self._ran.add(len(self.checks))
            self.checks.append((batch, kind, status != "fail", label, command))
            self._check_starts.append(self._started_after)
            self._check_times.append(now)
        return any(r.status == "fail" for r in results)

    def _settle(
        self,
        batch: int,
        kind: str,
        status: str,
        label: str,
        tool: str | None,
        order: int | None = None,
    ) -> None:
        """Drop the earlier failures that this check answers.

        A test, lint, type or build failure needs a pass of the same tool.  A
        script written for the occasion is often replaced by another one, so
        any later clean check of its kind settles it.
        """
        current = self._started_after if order is None else order

        def answered(failed: str, failure: _Failure) -> bool:
            if self._separate:
                if failure.order >= current:
                    return False
            elif failure.batch >= batch:
                return False
            if status == "unproven":
                return failed == label and failure.shared
            return failed == label or (
                failure.kind == kind
                and (
                    failure.tool is None
                    or (failure.tool == tool and status == "pass")
                )
            )

        self._failing = {
            failed: failure
            for failed, failure in self._failing.items()
            if not answered(failed, failure)
        }

    def _open_failure(self, kind: str) -> bool:
        return any(failure.kind == kind for failure in self._failing.values())

    def _produced_at(self, path: str, created: float, modified: float) -> float:
        return modified if _SOURCE_FILE.search(path) else created

    def blocked_by(self) -> str | None:
        if self._separate:
            self._absorb_disk_changes()
            if not self.whole_step:
                return "step_not_whole"
        return super().blocked_by()

    def _absorb_disk_changes(self) -> bool:
        if not self._separate:
            return super()._absorb_disk_changes()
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
            seen = self._disk_seen.get(path)
            if seen is not None and when <= seen:
                continue
            batch = next(
                (i for i, end in enumerate(self.batch_ends) if when <= end + 0.5),
                len(self.batch_ends) - 1,
            )
            known = (
                self.produced
                if created >= self._started_at and not by_tool
                else self.files
            )
            if batch > known.get(path, -1):
                self._disk_seen[path] = when
                self._stale_at = (
                    when if self._stale_at is None else max(self._stale_at, when)
                )
                self._edited(batch)
                known[path] = batch
                found = True
                continue
            # Same step, rewritten again: earlier checks are stale.
            current = [
                at
                for c, start, at in zip(
                    self.checks, self._check_starts, self._check_times
                )
                if self._since_edit(c[0], start) and not self._stale(at)
            ] + [
                at
                for (b, _, start), at in zip(
                    self._unshown, self._unshown_times
                )
                if self._since_edit(b, start) and not self._stale(at)
            ]
            self._disk_seen[path] = when
            if any(at <= when for at in current):
                self._stale_at = (
                    when if self._stale_at is None else max(self._stale_at, when)
                )
                known[path] = max(known.get(path, -1), batch)
                self._reopen_version(batch)
                found = True
        return found

    def has_verified_pass_after_edit(self) -> bool:
        """True when at least one real check passed after the last edit and no failure is open.

        Excludes image-only ``view`` entries and scripts that merely exited 0
        without a stated check result (``ran``).
        """
        if self._failing:
            return False
        passed, _, _ = self._after_edit()
        return bool(passed)

    def post_pass_redundant_check_streak(self) -> int:
        """Consecutive verified passing checks since the last edit."""
        if self._failing:
            return 0
        if self._batch_failed and self._batch_failed[-1]:
            return 0
        if not (self.files or (self.produced and self.named)):
            return 0
        if not self._named_outputs_exist() or self._orphan_modules():
            return 0
        streak = 0
        for index in range(len(self.checks) - 1, -1, -1):
            check = self.checks[index]
            if not self._since_edit(check[0], self._check_starts[index]):
                continue
            if self._stale(self._check_times[index]):
                continue
            if not check[2]:
                break
            if check[1] == "view" or index in self._ran:
                continue
            streak += 1
        return streak

    def can_nudge_post_pass_tail(self, min_extra_checks: int = 2) -> bool:
        """True only when redundant passing checks ran with every safety guard green."""
        if self._separate:
            self._absorb_disk_changes()
        return (
            not self._failing
            and self.has_verified_pass_after_edit()
            and self._named_outputs_exist()
            and not self._orphan_modules()
            and self.post_pass_redundant_check_streak() >= min_extra_checks
        )

    def _after_edit(self) -> tuple[list[tuple[int, str, bool, str, str]], list[str], list[str]]:
        """Since the last edit: passed checks, scripts that ran, images opened."""
        passed, ran, opened = [], [], []
        for index, check in enumerate(self.checks):
            if (
                not check[2]
                or not self._since_edit(check[0], self._check_starts[index])
                or self._stale(self._check_times[index])
            ):
                continue
            if check[1] == "view":
                opened.append(check[3])
            elif index in self._ran:
                ran.append(check[3])
            else:
                passed.append(check)
        return passed, ran, opened

    def _unshown_after_edit(self) -> list[str]:
        return [
            label
            for (batch, label, start), when in zip(self._unshown, self._unshown_times)
            if self._since_edit(batch, start) and not self._stale(when)
        ]

    def _prompt_header(self) -> str:
        return _PROMPT_WITH_CHECKLIST if self.checklist_items else _PROMPT

    def _check_rows(self) -> list[str]:
        passed, ran, opened = self._after_edit()
        rows = [
            f"- [C{number}] {check[1]} | pass | {check[3]}"
            for number, check in enumerate(passed, 1)
        ]
        rows += [f"- ran, no result stated | {label}" for label in ran]
        rows += [f"- no result established | {x}" for x in self._unshown_after_edit()]
        return rows + [f"- image opened | {name}" for name in opened]

    def note_delivered(self, delivery_id: str) -> None:
        """V27: remember which version a delivery carried."""
        self._delivered[delivery_id] = self._asked_for_edit

    def note_visible(self, delivery_id: str) -> None:
        """V27: the model saw this delivery."""
        self._visible.add(delivery_id)
        self._delivered.pop(delivery_id, None)

    def note_still_valid(self, delivery_id: str) -> bool:
        """V27: a queued note still describes the current file version."""
        if not self._separate:
            return True
        self._absorb_disk_changes()
        version = self._delivered.get(delivery_id)
        return version is None or version == self._version()

    def reopen(self, delivery_id: str | None = None) -> None:
        """The note was withdrawn before the model saw it.

        With a delivery id, an older note or one already visible cannot reopen
        a newer confirmed state.
        """
        if not self._separate or delivery_id is None:
            super().reopen()
            return
        if delivery_id in self._visible:
            return
        version = self._delivered.pop(delivery_id, None)
        if version is not None and version != self._asked_for_edit:
            return
        super().reopen()

    def _forbidden_item(self, need: str) -> bool:
        if self.item_forbidden is not None and self.item_forbidden(need):
            return True
        return self.runs_banned and _ASKS_TO_RUN.search(need) is not None

    def verified_message(
        self, items: list[tuple[str, str, str]], numbers: list[int]
    ) -> str:
        if self._separate:
            self._absorb_disk_changes()
        passed, ran, opened = self._after_edit()
        unshown = self._unshown_after_edit()
        if self._separate:
            if self.runs_banned or self.item_forbidden is not None:
                kept = [
                    (item, number)
                    for item, number in zip(items, numbers)
                    if not self._forbidden_item(item[0])
                ]
                items = [item for item, _ in kept]
                numbers = [number for _, number in kept]
            # The note may not carry an order or a question in someone's words.
            items = [
                (quotable(need, f"requested item {n}"), *rest)
                for n, (need, *rest) in enumerate(items, 1)
            ]
            passed = [(*c[:3], quotable(c[3], f"{c[1]} check"), c[4]) for c in passed]
            ran, unshown = ([quotable(x, "a command") for x in xs] for xs in (ran, unshown))
            opened = [quotable(x, "an image") for x in opened]
        matched: dict[str, list[str]] = {}
        unmatched: list[str] = []
        unseen: list[str] = []
        for (need, status, _), number in zip(items, numbers):
            check = passed[number - 1] if 0 < number <= len(passed) else None
            if (
                status == "met"
                and check is not None
                and (check[1] == "behavior" or _ABOUT_STATIC.search(need))
            ):
                matched.setdefault(check[3], []).append(need)
            else:
                (unmatched if status == "met" else unseen).append(need)
        if self._compact_v30:
            return self._compact_verified_message(
                passed, ran, unshown, unmatched, unseen
            )
        facts = [
            (FINISH_LABELS["passed"], [f"`{c[3]}`" for c in passed]),
            (FINISH_LABELS["ran"], [f"`{x}`" for x in ran]),
            (FINISH_LABELS["unshown"], [f"`{x}`" for x in unshown]),
            (FINISH_LABELS["opened"], opened),
            *(
                (FINISH_LABELS["matched"].format(check=check), needs)
                for check, needs in matched.items()
            ),
            (FINISH_LABELS["unmatched"], unmatched),
            (FINISH_LABELS["unseen"], unseen),
        ]
        note = " ".join(
            f"{name}: {_listed(values)}." for name, values in facts if values
        )
        if not passed:
            note = FINISH_TEXTS["none"].format(note=note)
        if not unmatched and not unseen:
            return FINISH_TEXTS["name"].format(note=note)
        return FINISH_TEXTS["list" if self.runs_banned else "cover"].format(note=note)

    def _compact_verified_message(
        self,
        passed: list[tuple[int, str, bool, str, str]],
        ran: list[str],
        unshown: list[str],
        unmatched: list[str],
        unseen: list[str],
    ) -> str:
        if passed and not unmatched and not unseen:
            passed_text = _compact_list(
                [f"`{c[3]}`" for c in passed], limit=60
            )
            return COMPACT_FINISH_TEXTS["pass"].format(passed=passed_text)
        parts: list[str] = []
        if passed:
            parts.append(
                f"Passed: {_compact_list([f'`{c[3]}`' for c in passed], 40)}."
            )
        elif ran:
            parts.append(
                f"Exit 0 (no result): {_compact_list([f'`{x}`' for x in ran], 35)}."
            )
        if unshown:
            parts.append(
                f"Unshown: {_compact_list([f'`{x}`' for x in unshown], 30)}."
            )
        if unmatched:
            parts.append(f"File-only: {_compact_list(unmatched, 45)}.")
        if unseen:
            parts.append(f"Unverified: {_compact_list(unseen, 45)}.")
        note = " ".join(parts)
        if not passed:
            if not unmatched and not unseen:
                if self.runs_banned:
                    return COMPACT_FINISH_TEXTS["list"].format(
                        note=(
                            "No passing check since last edit."
                            f"{f' {note}' if note else ''}"
                        )
                    )
                return COMPACT_FINISH_TEXTS["none"].format(
                    note=f" {note}" if note else ""
                )
            note = (
                "No passing check since last edit."
                f"{f' {note}' if note else ''}"
            )
        key = "list" if self.runs_banned else "cover"
        return COMPACT_FINISH_TEXTS[key].format(note=note)
