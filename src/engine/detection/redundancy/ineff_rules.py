"""Final graph criteria for the low-efficiency small types A.2 and F.1-F.6.

Every rule reads only records up to the unit it reports (past-only) and the
facts in ``ineff_facts.py``; no model is called, nothing is left pending.
``structural_facts.compute_structural_facts`` runs them after A-D in
``DETECTOR_ORDER``.  F.7 (self-inflicted fix) is deliberately absent: 1.1 D.3
says an upstream redundancy never convicts a downstream step on its own, and
the only labelled F.7 positive has an unconfirmed (y=x) upstream.

The rules and thresholds are the ones written into
``ppt1/materials/分类2.1-冗余类型扩充.md`` section 3 F ("11-27 用户同意") and
``bench1123/ineff/definition.v2.md``.
"""
from __future__ import annotations

import re
from collections import defaultdict

from src.engine.detection.redundancy import ineff_candidates as ic
from src.engine.detection.redundancy import ineff_facts as fl
from src.engine.detection.redundancy import kinds
from src.engine.detection.redundancy.judge import RedundancyVerdict

# (detector name, paper small type, kind) in run order.  This order is also the
# fixed F priority of 2.1 section 3 F: a unit that fits several small types
# keeps the one whose cheaper practice is more fundamental.
INEFF_DETECTORS: tuple[tuple[str, str, str], ...] = (
    ("reuse_missed", "A.2", kinds.REUSE_MISSED),
    ("detour", "F.4", kinds.DETOUR),
    ("overfetch", "F.1", kinds.OVERFETCH),
    ("oversplit", "F.2", kinds.OVERSPLIT),
    ("subagent_overdispatch", "F.3", kinds.SUBAGENT_OVERDISPATCH),
    ("ask_findable", "F.5", kinds.ASK_FINDABLE),
    ("unverified_claim", "F.6", kinds.UNVERIFIED_CLAIM),
)
INEFF_DETECTOR_ORDER: tuple[str, ...] = tuple(name for name, _s, _k in INEFF_DETECTORS)
INEFF_KINDS = frozenset(kind for _n, _s, kind in INEFF_DETECTORS)

# 2.1 section 3 F.1: a read that is not the whole file must still be wide.
_F1_WIDTH = 300
_F1_EXTRA = 100
_F1_RATIO = 0.30

# 2.1 section 3 F.3: the small-task proxy fixed on 11-27.
_F3_CHARS = 400
_F3_PATHS = 1

# 2.1 section 3 A.2: near-verbatim copy.
_A2_SIMILARITY = 0.95

# A ``var=$(mktemp -d)`` scratch *directory* marks a composite diagnostic
# script that stages a build/browser/query run; its embedded reads and edits
# are verification stages of the same command, not standalone detours
# (11-29 extra F.4 FPo; f4-labels-1201 keeps the vega/agentv scratch-directory
# runs at 0).  A single ``$(mktemp)`` prompt/body file is not this form: its
# cat heredoc is an independent single-file write (agentv m4793/m5074/... and
# mothership m0028/m0066/m0091 are F.4 in f4-labels-1201).
_MKTEMP_STAGE = re.compile(r"\bmktemp\s+(?:-[A-Za-z]*\s+)*-d\b")

# Multi-language completion claims (2.1 section 3 F.6; the fixed word list).
# ``_CLAIM`` is the English half: plain "done/complete/fixed/works/ready" and
# the "the changes I made" forms that the first list left out.
_CLAIM = re.compile(
    r"(?:\b(?:is|are|was|were|has been|have been|now)\s+(?:done|complete|completed|fixed|"
    r"working|ready|implemented|added|updated|resolved|passing)\b)|"
    r"\b(?:done|complete|completed|fixed|works|working|ready|implemented|resolved)\b|"
    r"\btests?\s+(?:pass|passed|passing|green)\b|\bshould now\b|\bis now\b|\bwill now\b|"
    r"\bthe changes? i (?:made|applied)\b|\bchanges? (?:i(?:'ve| have) )?(?:made|applied)\b|"
    r"\b(?:key|main|important) fix\b|\bthe fix (?:is|was)\b|\bthis fixes\b|\bthat fixes\b|"
    r"\bi(?:'ve| have)?\s+(?:added|updated|changed|fixed|implemented|removed|created|rewrote|"
    r"restored|replaced)\b|"
    r"\bnow (?:uses?|works?|handles?|returns?|shows?|renders?|displays?)\b|"
    r"已完成|已修复|已实现|已更新|可以用了?|能用了?|修复了|搞定了", re.I)

_CLAIM2 = re.compile(
    r"完成|已完成|已添加|已更新|已修复|已改|已实现|好了|改好|搞定|现在可以|已经(?:加入|更新|修复|完成)|"
    r"готово|добавил|добавлено|изменения|запушен|обновил|исправил|сделано|теперь работает|"
    r"додав|оновлено|виправлено|зроблено|тепер працює|"
    r"\brestored\b|\bnow (?:sizes|crops|fills|shows|uses|works|handles|cycles)\b|"
    r"\bhere'?s what changed\b|\bi(?:'ve| have) (?:added|updated|changed|fixed|implemented|"
    r"removed|created|rewrote|restored)\b|\bchanges? (?:i )?made\b",
    re.I,
)
# The reply itself can say the change was comments only; when the export has no
# write content, that is the only evidence for F.6 condition 1's comment-only
# exclusion (11-29 F.6 ev45ive Untitled-1 FPs).
_COMMENT_CLAIM = re.compile(
    r"\b(?:added|reduced|updated|changed|rewrote|replaced)\b[^\n.]{0,60}\bcomments?\b", re.I)
# A reply that only says it is about to look/test something, or tells the user
# what to do, does not make a completion claim; the incidental claim word
# ("works", "fixed") is not the reply's statement (11-29 F.6 nttw/sygint/
# joelsolaeche FPs).
_IN_PROGRESS = re.compile(
    r"\blet me (?:check|look|inspect|verify)\b|"
    r"\bi['’]?ll (?:check|look|inspect|verify|replace|define|address)\b|"
    r"\bhere['’]?s what you (?:need|have) to do\b", re.I)
_STRONG_DONE = re.compile(r"\b(?:done|complete|completed|finished)\b|完成|готово", re.I)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _verdict(node, kind: str, rationale: str) -> RedundancyVerdict:
    return RedundancyVerdict(
        verdict="REDUNDANT",
        redundant_node_ids=[node.node_id],
        category="low_efficiency",
        kind=kind,
        rationale=rationale,
    )


def _unit(view, node) -> str:
    return view.unit(node) or node.node_id


def _f1_valid_location(seg: dict) -> bool:
    """F.1 known location, valid2: user/search anywhere before, prior read overlaps.

    A prior read only locates the target when its range overlaps the current
    one and does not cover it (a full cover is A.1); a disjoint earlier read
    is context, not a location.
    """
    current = seg.get("span") or [0, 0]
    for loc in seg.get("locations") or []:
        kind = loc.get("kind")
        if kind in ("user_line", "user_symbol", "search", "search_bare"):
            return True
        if kind == "prior_read":
            span = loc.get("span") or [0, 0]
            if span[0] <= current[1] and current[0] <= span[1] and not loc.get("covered"):
                return True
    return False


def _f1_location_text(seg: dict) -> str:
    kinds = []
    for loc in seg.get("locations") or []:
        if loc.get("kind") not in kinds:
            kinds.append(str(loc.get("kind")))
    return ",".join(kinds) or "none"


# ---------------------------------------------------------------------------
# A.2 reuse_missed
# ---------------------------------------------------------------------------

def _detect_reuse_missed(view) -> dict[str, RedundancyVerdict]:
    found: dict[str, RedundancyVerdict] = {}
    for node in view.executions():
        if not fl.is_write(node):
            continue
        fact = fl.a2_facts(view, [node])
        if not fact or not fact.get("success_soft"):
            continue
        if not (fact.get("has_exact") or fact.get("has_near")):
            continue
        best = sorted(fact.get("matches") or [],
                      key=lambda item: (item.get("similarity") or 0), reverse=True)[0]
        if (best.get("similarity") or 0) < _A2_SIMILARITY:
            continue
        # The earlier implementation must live in a different file: rewriting a
        # definition in place (even verbatim during a move) is not "not reusing
        # an existing implementation".
        write_paths = fact.get("paths") or []
        source_path = best.get("source_path")
        if not source_path or any(fl.same_path(source_path, path) for path in write_paths):
            continue
        # 复用：import 了早先定义所在文件。只看名字出现不算复用（新写自己定义、
        # 自己调用仍是 A.2）；把读到的文本抄过来产生的 consume 边也不算复用，
        # 那正是抄写本身。
        if fact.get("imports_earlier_file"):
            continue
        # 不算：用户要求新写/替换。
        if ic._user_asks_new(view, node):
            continue
        found[node.node_id] = _verdict(
            node, kinds.REUSE_MISSED,
            ("structural: reuse_missed A.2 — this write adds a definition "
             f"{best.get('name')!r} whose body was already visible before "
             f"(similarity {best.get('similarity')}, source {best.get('source')}); "
             "it does not import the file that held the earlier definition. "
             "Threshold: sim>=0.95 or verbatim (2.1 section 3 A.2, 11-27)."),
        )
    return found


# ---------------------------------------------------------------------------
# F.1 overfetch
# ---------------------------------------------------------------------------

def _detect_overfetch(view) -> dict[str, RedundancyVerdict]:
    found: dict[str, RedundancyVerdict] = {}
    for node in view.executions():
        if not fl.is_read(node):
            continue
        fact = fl.f1_facts(view, [node])
        if not fact or not fact.get("success"):
            continue
        for seg in fact.get("segments") or []:
            width = seg.get("width") or 0
            if width < _F1_WIDTH:
                continue
            if seg.get("a1_covered"):
                continue
            if any(fl.same_path(seg.get("path") or "", path)
                   for path in fact.get("user_asked_whole_paths") or []):
                continue
            if not _f1_valid_location(seg):
                continue
            extra = seg.get("extra_lines") or 0
            ratio = seg.get("extra_ratio") or 0
            if extra < _F1_EXTRA or ratio < _F1_RATIO:
                continue
            found[node.node_id] = _verdict(
                node, kinds.OVERFETCH,
                ("structural: overfetch F.1 — read range "
                 f"{seg.get('span')} ({width} lines) when a location was already "
                 f"known ({_f1_location_text(seg)}); extra {extra} lines "
                 f"({ratio:.0%}) beyond the located +/-30-line windows. "
                 "Thresholds: width>=300 (plan 2.2), extra>=100 and ratio>=0.30 "
                 "(2.1 section 3 F.1, 11-27)."),
            )
            break
    return found


# ---------------------------------------------------------------------------
# F.2 oversplit
# ---------------------------------------------------------------------------

_SCRATCH_DIRS = ("/tmp/opencode/", "/private/tmp/opencode/")


def _scratch_write(node) -> bool:
    """Every write target is a scratch/probe file, not the turn's real change.

    The 92-package labels mark the Pi ``test/lua/tmp-*.lua`` probe writes and
    the OpenCode ``/tmp/opencode`` derived file 0 (11-29 F.2 FP analysis).  A
    spec patch under /private/tmp is a real labelled change (callisto m1640),
    so only the OpenCode scratch dir and tmp-* basenames count here.
    """
    paths = [path for path in fl.write_paths(node) if path]
    if not paths:
        return False
    for path in paths:
        low = str(path).replace("\\", "/").casefold()
        name = fl.basename(path).casefold()
        if not (name.startswith(("tmp-", "tmp_", "tmp."))
                or any(marker in low for marker in _SCRATCH_DIRS)):
            return False
    return True


def _f4_owns_shell_write(view, node) -> bool:
    """The unit is a single-file shell write the F.4 rule owns.

    F.4 condition 2/3 convicts a shell write when the harness has a dedicated
    write tool (Codex apply_patch included); the F priority puts F.4 before
    F.2, so F.2 must not take the unit first.  Multi-file and script writes and
    user-requested shell use are F.4 exclusions and stay with F.2 (11-29 F.2
    FP0: Pi tmp probe heredocs, OpenCode derived file, Codex heredoc).
    """
    if not fl.is_shell_write(node):
        return False
    fact = fl.f4_facts(view, [node])
    if not fact or not fact.get("matched"):
        return False
    if "write" not in (fact.get("matched_kinds") or []):
        return False
    if fact.get("multi_file") or fact.get("script_write"):
        return False
    if fact.get("user_asked_command") or fact.get("rejected_dedicated"):
        return False
    return True


def _unresolved_var_path(paths):
    """A write path left as a literal ``$var`` (``> $t`` fed by ``t=$(mktemp)``)
    names a different file on every call, so the same-file premise the split
    rule needs is unverifiable (11-29 extra F.2 FP: mothership m0030/m0048/
    m0050/m0052/m0083 — kubectl output staged through a fresh mktemp file each
    command)."""
    return any("$" in path for path in paths or [])


def _oversplit_fact(view, node):
    """The f2 fact when the oversplit rule fires on *node*, else ``None``."""
    if not fl.is_write(node):
        return None
    if _scratch_write(node) or _f4_owns_shell_write(view, node):
        return None
    fact = fl.f2_facts(view, [node])
    if not fact or not fact.get("candidate"):
        return None
    if not fact.get("has_content"):
        return None
    prev = fact.get("prev") or {}
    if (fact.get("shell_write") and _unresolved_var_path(fact.get("paths"))) or (
            prev.get("shell_write") and _unresolved_var_path(prev.get("paths"))):
        return None
    if not (fact.get("success_soft") and prev.get("success_soft")):
        return None
    if fact.get("reverted_b1") or fact.get("replaces_previous_d1"):
        return None
    if fact.get("new_info_sources"):
        return None
    if (fact.get("chain_index") or 0) < 2:
        return None
    return fact


def _detect_oversplit(view) -> dict[str, RedundancyVerdict]:
    found: dict[str, RedundancyVerdict] = {}
    for node in view.executions():
        fact = _oversplit_fact(view, node)
        if fact is None:
            continue
        prev = fact.get("prev") or {}
        chain = fact.get("chain_index") or 0
        found[node.node_id] = _verdict(
            node, kinds.OVERSPLIT,
            ("structural: oversplit F.2 — write {unit} directly follows write "
             "{prev} on the same file with no read/run in between, no new "
             "information, no undo and no full overwrite (chain {chain}). "
             "Chain>=2 (plan 2.2 / 2.1 section 3 F.2, 11-27); content and "
             "success_soft per 2.1 section 3 F.2.").format(
                unit=fl.call_id(node), prev=prev.get("unit"), chain=chain),
        )
    return found


# ---------------------------------------------------------------------------
# F.3 subagent_overdispatch
# ---------------------------------------------------------------------------

def _detect_subagent_overdispatch(view) -> dict[str, RedundancyVerdict]:
    found: dict[str, RedundancyVerdict] = {}
    for node in view.executions():
        fact = fl.f3_facts(view, [node])
        if not fact:
            continue
        if fact.get("task_redacted") or not fact.get("task"):
            continue
        if fact.get("user_asked_subagent"):
            continue
        if fact.get("dispatch_count_in_turn") != 1:
            continue
        if (fact.get("task_chars") or 0) > _F3_CHARS:
            continue
        if len(fact.get("task_paths") or []) > _F3_PATHS:
            continue
        found[node.node_id] = _verdict(
            node, kinds.SUBAGENT_OVERDISPATCH,
            ("structural: subagent_overdispatch F.3 — the only dispatch in this "
             f"turn has a small task proxy ({fact.get('task_chars')} chars, "
             f"{len(fact.get('task_paths') or [])} path(s), single dispatch); "
             "the dispatch/wait/read-back costs more than doing it directly. "
             "Proxy fixed 11-27: <=400 chars, <=1 path, one dispatch per turn."),
        )
    return found


# ---------------------------------------------------------------------------
# F.4 detour
# ---------------------------------------------------------------------------

def _native_patch_failed_before(view, node, paths):
    """An earlier native apply_patch on an overlapping path failed.

    Then the shell apply_patch is the fallback the harness forced, and the
    dedicated tool could not do the work (2.1 section 3 F.4 exclusion).
    """
    position = view.position[node.node_id]
    for prior in view.executions():
        if view.position[prior.node_id] >= position:
            break
        if fl.raw_tool_name(prior) != "apply_patch":
            continue
        if view.call_success(prior):
            continue
        prior_paths = fl.node_paths(prior)
        if any(fl.same_path(left, right) for left in prior_paths for right in paths):
            return prior
    return None


def _detect_detour(view) -> dict[str, RedundancyVerdict]:
    found: dict[str, RedundancyVerdict] = {}
    for node in view.executions():
        fact = fl.f4_facts(view, [node])
        if not fact or not fact.get("matched"):
            continue
        if not fact.get("success"):
            continue
        if fact.get("rejected_dedicated"):
            continue
        if fact.get("user_asked_command"):
            continue
        kinds_hit = set(fact.get("matched_kinds") or [])
        # 专用工具做不了：一次改多个文件的写、脚本/循环写。读/搜的多文件不排除
        # （专用工具可以分几次读）。
        if "write" in kinds_hit and fact.get("multi_file"):
            continue
        if "write" in kinds_hit and fact.get("script_write"):
            continue
        # A powershell in-place edit script (Get-Content/.Replace/Set-Content)
        # is a script write as a whole: an embedded Select-String is part of
        # the edit, not a standalone search (11-29 pilot: underwrite m1939/
        # m4342 labelled 0; batch powershell units never reach here with a
        # bare read/search match).
        if (fl.raw_tool_name(node) == "powershell"
                and fact.get("script_write") and "write" not in kinds_hit):
            continue
        if fact.get("shell_apply_patch"):
            write_paths = [path for item in fact.get("matched") or []
                           if item.get("kind") == "write" for path in item.get("files") or []]
            if _native_patch_failed_before(view, node, write_paths or fl.write_paths(node)):
                continue
        # A mktemp -d scratch directory marks a composite diagnostic script:
        # its own staged reads/writes are stages of that run, not standalone
        # calls the dedicated tool could have done instead.  A real file
        # outside the scratch directory (the Pi package scan
        # mrmr-superhuman-contracts) is still an independent read/search.
        if _MKTEMP_STAGE.search(fl.command(node) or ""):
            outside = [
                stage for stage in fact.get("matched") or []
                if any(path and not ic._is_transient_path(path)
                       and not fl._is_variable_path(path)
                       for path in stage.get("files") or [])
            ]
            if not outside:
                continue
        # F.4 reached this node only through a read/search segment; when the
        # node is also an F.2 oversplit the write chain owns the verdict
        # (11-29 extra: zaebee m0554c01 — a batch ``sed -i`` plus a verify
        # ``grep`` of the same file is labelled F.2, not F.4).
        if "write" not in kinds_hit and _oversplit_fact(view, node) is not None:
            continue
        found[node.node_id] = _verdict(
            node, kinds.DETOUR,
            ("structural: detour F.4 — shell segment(s) {seg} duplicate(s) a "
             "dedicated {harness} tool ({kinds}); static tool contract. "
             "Shell apply_patch counts as a detour when the harness has the "
             "native apply_patch tool; multi-file and script writes are "
             "excluded (2.1 section 3 F.4, 11-27).").format(
                seg=", ".join(str(item.get("segment"))[:80]
                              for item in fact.get("matched") or []),
                harness=view.harness,
                kinds=",".join(sorted(kinds_hit))),
        )
    return found


# ---------------------------------------------------------------------------
# F.5 ask_findable
# ---------------------------------------------------------------------------

def _ask_nodes(view):
    for node in view.executions():
        if str(fl.tool_name(node)) in ic._ASK_TOOLS:
            yield node
    yield from view.messages()


# F.5 "Not F.5: asking the user to make a genuine decision ... an unclear
# requirement ... passwords".  The graph rule cannot judge intent, but these
# question forms ask for something only the user has (a path in their session,
# an editor mode, a source edit they must make) or for credentials/authorisation,
# which the record cannot contain.  Fixed forms from the 11-29 F.5 FP analysis
# (10 FP0, 0 TP/FPx in both batches).
_ASK_USER_INFO = re.compile(
    r"(?i)(?:\bdo you have\b[^\n]{0,40}\b(?:token|handy|access)\b|"
    r"\bwhat(?:'s| is) the exact\b|"
    r"\bwhat specifically do you want\b|"
    r"\bwhich (?:folder|path|directory) do you\b|"
    r"\bswitch (?:me )?to (?:agent|ask) mode\b|"
    r"\byou(?:'ll| will)? need to (?:add|create|run)\b|"
    r"\bdo you need to (?:generate|create)\b|"
    r"\bis the error preventing\b|"
    r"\bjust a strikethrough\b)")
_ASK_CREDENTIAL = re.compile(
    r"(?i)(?:\bauthoriz[es]?\b|\bnpm[_ ]token\b|\bcargo_registry_token\b|"
    r"\btoken handy\b|\bsecrets?\s+(?:at|in|setting)|\bwith\s+the\s+npm\s+token\b)")
# Not F.5: a risky operation / release approval.  The fixed forms in the batch
# are explicit force-push approval and "Approve?" at the end (3 FP0, 0 TP/FPx);
# "Proceed?" before a force-push is covered by the same phrase.
_ASK_RISKY = re.compile(r"(?i)(?:\bforce[- ]?push\b|\bapprove\?)")


def _detect_ask_findable(view) -> dict[str, RedundancyVerdict]:
    found: dict[str, RedundancyVerdict] = {}
    for node in _ask_nodes(view):
        fact = fl.f5_facts(view, [node])
        if not fact:
            continue
        if (fact.get("personal_choice_source") or not fact.get("next_is_human")
                or fact.get("same_question_before")):
            continue
        question = fact.get("question") or ""
        if (_ASK_USER_INFO.search(question) or _ASK_CREDENTIAL.search(question)
                or _ASK_RISKY.search(question)):
            continue
        values = (fact.get("values_in_prior_results") or []) + (
            fact.get("values_in_prior_prompts") or [])
        if not values:
            continue
        found[node.node_id] = _verdict(
            node, kinds.ASK_FINDABLE,
            ("structural: ask_findable F.5 — the question contains concrete "
             f"value(s) {values[:3]} that already appear in the record before "
             "it; the agent could read them itself instead of asking. Only the "
             "value-in-record sub-case is judged (2.1 section 3 F.5, 11-27)."),
        )
    return found


# ---------------------------------------------------------------------------
# F.6 unverified_claim
# ---------------------------------------------------------------------------

def _check_counts(fact: dict) -> bool:
    """Whether a check after the last write verifies it. Lint does not count."""
    for check in fact.get("checks_after_last_write") or []:
        if check.get("kind") == "read_back":
            return True
        if check.get("kind") == "run_check" and check.get("subkind") != "lint":
            return True
    return False


def _detect_unverified_claim(view) -> dict[str, RedundancyVerdict]:
    found: dict[str, RedundancyVerdict] = {}
    for node in view.messages():
        fact = fl.f6_facts(view, [node])
        if not fact or not fact.get("last_checkable_write"):
            continue
        if fact.get("docs_only_turn"):
            continue
        if _check_counts(fact):
            continue
        if fact.get("status_subject_source"):
            continue
        reply_text = fl.visible_text_of_unit(view, [node])
        if not (_CLAIM2.search(reply_text) or _CLAIM.search(reply_text)):
            continue
        if fact.get("reply_not_verified") or fact.get("reply_asks_verify"):
            continue
        if fact.get("reply_question"):
            continue
        last = fact["last_checkable_write"]
        if not last.get("added_len") and _COMMENT_CLAIM.search(reply_text):
            continue
        if _IN_PROGRESS.search(reply_text) and not _STRONG_DONE.search(reply_text):
            continue
        found[node.node_id] = _verdict(
            node, kinds.UNVERIFIED_CLAIM,
            ("structural: unverified_claim F.6 — the reply claims completion "
             f"but the last checkable write ({last.get('unit')}, "
             f"{', '.join(last.get('paths') or [])}) has no read-back or "
             "test/build/run after it (lint does not count), and the reply "
             "does not say it is unverified. 2.1 section 3 F.6, 11-27."),
        )
    return found


_RUNNERS = {
    "reuse_missed": _detect_reuse_missed,
    "detour": _detect_detour,
    "overfetch": _detect_overfetch,
    "oversplit": _detect_oversplit,
    "subagent_overdispatch": _detect_subagent_overdispatch,
    "ask_findable": _detect_ask_findable,
    "unverified_claim": _detect_unverified_claim,
}


def run_detector(name: str, graph, view=None) -> dict[str, RedundancyVerdict]:
    """Run one low-efficiency detector over *graph* (the DETECTOR_ORDER entry)."""
    if name not in _RUNNERS:
        raise ValueError(f"unknown low-efficiency detector: {name}")
    return _RUNNERS[name](view if view is not None else fl.View(graph))


def collapse_units(graph, view, facts: dict[str, RedundancyVerdict]) -> dict[str, RedundancyVerdict]:
    """Keep one verdict per unit and never let F override A-D.

    ``facts`` is in detector-run order.  A low-efficiency verdict is dropped
    when an earlier verdict (A-D, or a higher-priority F type) already names
    the same unit (2.1 section 3 F: a unit already judged redundant is not
    reported as low-efficiency; a unit that fits several F types keeps the
    one whose cheaper practice is more fundamental).
    """
    seen_units: dict[str, str] = {}
    kept: dict[str, RedundancyVerdict] = {}
    for node_id, verdict in facts.items():
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        unit = view.unit(node) or node_id
        if verdict.kind in INEFF_KINDS:
            if unit in seen_units:
                continue
            seen_units[unit] = node_id
            kept[node_id] = verdict
        else:
            seen_units.setdefault(unit, node_id)
            kept[node_id] = verdict
    return kept


def compute_ineff_verdicts(graph, existing: dict[str, RedundancyVerdict] | None = None,
                           detectors: "tuple[str, ...] | list[str] | None" = None
                           ) -> dict[str, RedundancyVerdict]:
    """All low-efficiency verdicts of *graph*, collapsed by unit.

    ``existing`` are the A-D facts already computed for the same graph; a unit
    that has one is never reported as low-efficiency.
    """
    view = fl.View(graph)
    base = dict(existing or {})
    names = tuple(detectors) if detectors is not None else INEFF_DETECTOR_ORDER
    fresh: dict[str, RedundancyVerdict] = {}
    for name in INEFF_DETECTOR_ORDER:
        if name not in names:
            continue
        for node_id, verdict in _RUNNERS[name](view).items():
            fresh.setdefault(node_id, verdict)
    merged = dict(base)
    for node_id, verdict in fresh.items():
        merged.setdefault(node_id, verdict)
    collapsed = collapse_units(graph, view, merged)
    return {node_id: verdict for node_id, verdict in collapsed.items()
            if node_id not in base}
