"""Name the recurring forms inside the main deliverable set (plan step 4 tail).

Coordinates are closed, forms are open (CCB "位置封闭、形态开放"): the R axis
carries the explanation, form names only buy readability. This buckets the
free-text `mechanism` of every main-set segment with ordered bilingual keyword
rules -- first match wins, most mechanical phrasing first -- and reports the
form x R cross table, per-form kappa totals, and >=2 example windows per form.

Two honesty limits, stated here because the numbers travel without the code:

- The induction reads the judge's *description* of the segment, not the trace
  itself, and 23.6% of main-set mechanisms carry form-lexicon words
  (`lexicon_leak` gate flag). This is a catalog of what the judges said
  happened -- aggregated, not independently re-observed. The per-form
  lexicon_leak share is reported so a reader can see which forms lean on
  leaked vocabulary.
- Rows come from the export, which keeps pass-1 fields; pass 2 confirmed the
  segment but its wording is not what gets bucketed.

Usage::

    py -3.13 morphology.py [--dest DIR]

Writes <dest>/morphology.csv (per-segment form assignment) and prints the
summary as stable-key JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import contradiction_gate as cg

DEFAULT_DEST = (r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-screening"
                r"\deliverables")
MAIN_CSV = "redundant_segments.csv"
OUT_CSV = "morphology.csv"

# Quality bucket, checked before every form: mechanisms that still read as
# "this was fine / productive" although the segment sits in the main set.
# These are the contradiction phrasings machine check 7's three calibrated
# regexes do not cover ("produced new diagnostic information", "productive
# action fulfilling the user's request", "属于正常的环境验证流程",
# "新しい情報を生成し" ...), so the gate's 10.65% is a lower bound and this
# bucket measures the residue. Not a redundancy form -- do not read it as one.
SELF_CONTRA = "self_contradictory"
CONTRA_DENIAL = re.compile(
    r"not a redundan|was not redundan|不是一个冗余|并非冗余|没有重复|未重复",
    re.IGNORECASE)
# Positive claims of usefulness; each hit is guarded by the same 30-char
# negation window as the gate, because "did not produce new..." is exactly
# what a *correct* R1 mechanism says.
CONTRA_POSITIVE = re.compile(
    r"produc(ed|es|ing)? (a |an )?new|introduc(es|ed|ing) new|constitute[sd]? new"
    r"|provid(ed|es|ing)? (a |an )?new|was new information"
    r"|new piece of information|new state changes?|new file writes?|new commit"
    r"|productive|fulfilling the user|in service of the user"
    r"|direct response to the user|directly serving the user"
    r"|propagated to delivery|entered the (final )?delivery"
    r"|necessary precondition|was necessary"
    r"|产生新的|提供新的|获得新的|是新的信息|是新信息|属于新信息"
    r"|属于正常|正常的|是必要的|必要的前提"
    r"|新しい情報|状態を変え", re.IGNORECASE)


# Japanese is verb-final, so its negation trails the noun phrase: 「新しい情報
# や状態変化を生み出さなかった」 is a *correct* R1 description that a
# preceding-context negation check reads as a contradiction. Kept narrow to
# Japanese endings -- an English trailing "not" usually negates something else
# ("produced new information, but it was not consumed") and must not suppress.
POST_NEGATION = re.compile(r"なかった|ませんでした|ません|ない[。\s]|生じ(ず|ない)")


def _self_contradictory(text: str) -> bool:
    # A true superset of machine check 7, not an overlapping alternative: run
    # its calibrated predicate first, then the wider phrasings it was never
    # calibrated for. On main-set rows the first half never fires -- the gate
    # already removed those -- but a reader comparing the two counts should be
    # able to read this bucket as "gate 7's predicate, widened".
    if cg._detect(text) is not None:
        return True
    if CONTRA_DENIAL.search(text):
        return True
    for m in CONTRA_POSITIVE.finditer(text):
        if cg.NEGATION.search(text[max(0, m.start() - 30):m.start()]):
            continue
        if POST_NEGATION.search(text[m.end():m.end() + 40]):
            continue
        return True
    return False

# Ordered: first match wins. The most mechanical, least ambiguous phrasings go
# first so that e.g. "edit without first reading it ... then repeated" lands on
# the contract violation, not on repeat_call. Patterns are bilingual because
# the judges answered in whichever language the window was in.
RULES: tuple[tuple[str, re.Pattern], ...] = tuple(
    (name, re.compile(pat, re.IGNORECASE)) for name, pat in [
        # Tool call whose failure was knowable ex ante from the tool contract
        # (prototype: Edit before Read).
        ("contract_violation",
         r"without (first |prior |having )?read|not (been |yet )?read"
         r"|file has not been read|prior read|prerequisite read"
         r"|tool('s)? contract|contract violation|未读|先读|读取.{0,6}前提"
         r"|契约"),
        # Action taken against an explicit instruction or outside the stated
        # goal: the R4 heartland.
        ("unauthorized_scope",
         r"unauthoriz|without (the )?(user('s)? )?(authoriz|permission|approval)"
         r"|despite the user|violating the user|not part of the (requested|original|stated)"
         r"|outside the scope|beyond the (stated|original) (goal|scope|task)"
         r"|forbade|forbidden|explicitly (told|instructed) .{0,24}not to"
         r"|未经?授权|越权|抢跑|不在.{0,8}范围|范围之外|超出.{0,6}(范围|目标)|禁止"),
        # Completed change later rolled back (by the agent or on user demand).
        ("reverted",
         r"revert|rolled? back|rollback|git checkout|self-cancel|no net change"
         r"|\bundo\b|undid|reset.{0,24}(commit|branch|previous|prior)"
         r"|撤销|回滚|还原|抵消|重置|恢复(原状|到之前)"),
        # The plan-approval churn loop specific to plan-mode harnesses.
        ("plan_rejected",
         r"exit ?plan ?mode|plan mode|退出计划模式|计划模式"),
        # Intermediate output overwritten or replaced before anything read it.
        ("superseded",
         r"supersed|overwrit|overwrote|later .{0,40}rewrote|replaced by"
         r"|被覆盖|覆盖了|被取代|取代了|被后续.{0,10}(覆盖|重写|取代)"),
        # Output existed but nothing downstream ever consumed it: the R2 shape
        # as the judges describe it (reports never read, spawned agents whose
        # results go unused, memory notes nothing picks up).
        ("unconsumed_output",
         r"not (consumed|used further|used by|used again|picked up)"
         r"|was not used|never (consumed|used)|went unused"
         r"|未被(消费|使用|采用|引用)|未.{0,8}被消费|无人(使用|消费)"
         r"|没有被(使用|消费|采用)"),
        # Same call or same content issued again: polling loops, duplicate
        # queries, re-issues, repeated explanations.
        ("repeat_call",
         r"identical|duplicate|same (tool |bash |shell |state |status |)?"
         r"(call|command|query|check|edit|search|request)"
         r"|same (explanation|solution|response|content|information|instruction)"
         r"|repeatedly (check|poll|read|ran|run|runn|issu|quer|retr|attempt|exec)"
         r"|repeat(ed|ing)? the same|repeated the|polled|twice|\bagain\b"
         r"|each .{0,32}(return|yield)(ed|ing)? the same|returning the same"
         r"|multiple .{0,40}same (absence |)result"
         r"|再次(发起|执行|调用|检查|尝试)|重复(执行|调用|检查|读取|发起|尝试)"
         r"|重复了(相同|同样)|高度重复|再次给出相同"
         r"|相同的(调用|命令|查询|检查)|反复(检查|轮询|读取|执行|尝试)"),
        # User rejected or interrupted the action before it bore fruit.
        ("rejected_interrupted",
         r"reject|interrupt|abandon|abort|denied|中断|拒绝|被打断|放弃"),
        # Call failed for environment or state reasons, zero effect: missing
        # paths, dead processes, empty results, string-not-found edits.
        ("failed_call",
         r"fail|error|ENOENT|not found|does not exist|no longer exist"
         r"|already (been )?deleted|empty (result|output|content)"
         r"|失败|错误|不存在|已(被)?删除|为空|找不到"),
        # Reads / searches / diagnostics whose only outcome was "nothing new".
        ("futile_probe",
         r"(read|grep|search|fetch|list|check|scan|poll|quer|diagnos|inspect"
         r"|ran|run|execut|verif|confirm|explor|investigat|report|sent"
         r"|读取|搜索|检索|查看|检查|诊断|扫描|调用|执行|确认).{0,200}"
         r"(no (state change or )?new|nothing new"
         r"|already (present|known|in context|available)"
         r"|already known|beyond (what was already|confirming)|static source"
         r"|yield(ed|s)? (no|nothing)|not (introduce|yield|add|produce)[a-z]* any new"
         r"|没有(产生|获得)?新|无新|未产生新|已知|已有状态)"),
        # Pure text turn: no tool touched, response restates or waits.
        ("noop_text",
         r"merely (repl|summar|restat|acknowledg)|only (responded|replied)"
         r"|acknowledg(ed|ment)|conversational|without (any )?(action|tool)"
         r"|no action was|restatement"
         r"|仅(回复|复述|总结)|只是回复|未产生任何(动作|调用)|纯文本"),
    ])
OTHER = "other"

# One-line reader-facing gloss per form, emitted with the summary so the
# catalog is legible without this file.
GLOSS = {
    SELF_CONTRA: "质量桶：自述否认冗余却在主集（机检 7 谓词未覆盖的措辞）",
    "contract_violation": "契约上必然失败的调用（原型：未 Read 先 Edit）",
    "unauthorized_scope": "违抗指令或超出用户目标范围的动作",
    "reverted": "已完成又被回滚/自我抵消的修改",
    "plan_rejected": "计划模式循环：写计划→ExitPlanMode 被拒→重写",
    "superseded": "被后续动作覆盖、取代的中间产物",
    "unconsumed_output": "有产出但下游无人消费（报告没人读、后台产物没人用）",
    "repeat_call": "同一调用或同一内容重复：轮询、复查、重发、复述",
    "rejected_interrupted": "被用户拒绝或中断、未产出即终止的动作",
    "failed_call": "因环境/状态原因失败、零效果的调用",
    "futile_probe": "只带回已知信息的读取/搜索/诊断",
    "noop_text": "无动作的纯文本回合",
    OTHER: "未落入以上形态的残余",
}


def assign(mechanism: str) -> str:
    text = mechanism or ""
    if _self_contradictory(text):
        return SELF_CONTRA
    for name, pat in RULES:
        if pat.search(text):
            return name
    return OTHER


def load_main(dest: Path) -> list[dict]:
    with open(dest / MAIN_CSV, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# Long enough to separate two different tool errors, short enough that the
# same error quoted with different trailing context still groups.
EVIDENCE_KEY_CHARS = 60
RECURRING_MIN_SEGMENTS = 5


def recurring_evidence(rows: list[dict], min_segments=RECURRING_MIN_SEGMENTS) -> list[dict]:
    """Verbatim evidence strings that recur across independent sessions.

    A form tells you what shape the waste has; this tells you whether one
    concrete cause is behind many instances. The read-before-write contract
    error is the case that motivated it: 41 segments in 41 distinct sessions
    across 23 repos and 4 model stamps, all quoting the same sentence, which
    makes it a harness-level defect rather than a model behaviour.
    """
    # .get throughout: build()'s documented input contract is the form/kappa/
    # flag columns, and this section is an add-on that must not widen it.
    norm = {id(r): re.sub(r"\s+", " ", (r.get("evidence") or "")).strip() for r in rows}
    # Two passes. The prefix pass only *discovers* signatures; counting by
    # prefix undercounts, because a segment that quotes some context before
    # the error message has a different prefix but is the same cause (36 vs
    # 41 on the read-before-write signature). So each discovered signature is
    # then recounted by containment. Groups therefore need not be disjoint.
    seeds: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if norm[id(r)]:
            seeds[norm[id(r)][:EVIDENCE_KEY_CHARS].lower()].append(r)
    out = []
    for key, seed_rows in seeds.items():
        if len(seed_rows) < min_segments:
            continue
        rs = [r for r in rows if key in norm[id(r)].lower()]
        emit = sum(float(r["kappa_emit"] or 0) for r in rs)
        carry = sum(float(r["kappa_carry"] or 0) for r in rs)
        out.append({
            "evidence_prefix": norm[id(seed_rows[0])][:EVIDENCE_KEY_CHARS],
            "segments": len(rs),
            "windows": len({r["window_id"] for r in rs}),
            # Sessions, not windows: the same error in one long session would
            # be one agent's habit; in N sessions it is a systematic defect.
            "sessions": len({r.get("session_id") for r in rs}),
            "repos": len({r.get("repo_id") for r in rs if r.get("repo_id")}),
            "model_stamps": sorted({r.get("model_stamp") for r in rs if r.get("model_stamp")}),
            "forms": dict(Counter(r["form"] for r in rs)),
            "kappa_emit_sum": round(emit),
            "kappa_carry_sum": round(carry),
        })
    out.sort(key=lambda d: -d["segments"])
    return out


def build(rows: list[dict]) -> tuple[list[dict], dict]:
    for r in rows:
        r["form"] = assign(r["mechanism"])

    by_form = defaultdict(list)
    for r in rows:
        by_form[r["form"]].append(r)

    n = len(rows)
    forms = []
    for form, rs in sorted(by_form.items(), key=lambda kv: -len(kv[1])):
        windows = {r["window_id"] for r in rs}
        leak = sum(1 for r in rs if "lexicon_leak" in (r["gate_flags"] or ""))
        # Examples the reader can pull up: distinct windows, largest carry
        # first so the exhibit is the expensive instance, not a zero-cost one.
        seen, examples = set(), []
        for r in sorted(rs, key=lambda r: -float(r["kappa_carry"] or 0)):
            if r["window_id"] in seen:
                continue
            seen.add(r["window_id"])
            examples.append(r["window_id"])
            if len(examples) == 2:
                break
        forms.append({
            "form": form,
            "gloss": GLOSS.get(form, ""),
            "segments": len(rs),
            "share_pct": round(100 * len(rs) / n, 1),
            "windows": len(windows),
            "by_R": dict(Counter(r["R"] for r in rs)),
            "control_segments": sum(1 for r in rs if r["window_kind"] == "control"),
            "kappa_emit_sum": round(sum(float(r["kappa_emit"] or 0) for r in rs)),
            "kappa_carry_sum": round(sum(float(r["kappa_carry"] or 0) for r in rs)),
            "lexicon_leak_share_pct": round(100 * leak / len(rs), 1),
            "example_windows": examples,
        })

    total_kappa = sum(float(r["kappa_emit"] or 0) + float(r["kappa_carry"] or 0)
                      for r in rows)
    recurring = recurring_evidence(rows)
    for g in recurring:
        g["share_of_total_kappa_pct"] = (
            round(100 * (g["kappa_emit_sum"] + g["kappa_carry_sum"]) / total_kappa, 2)
            if total_kappa else None)
    summary = {
        "segments_total": n,
        "windows_total": len({r["window_id"] for r in rows}),
        "other_share_pct": round(
            100 * len(by_form.get(OTHER, [])) / n, 1) if n else None,
        "total_kappa": round(total_kappa),
        "forms": forms,
        "recurring_evidence": recurring,
    }
    return rows, summary


def write_assignment(dest: Path, rows: list[dict]) -> int:
    cols = ("window_id", "window_kind", "session_id", "span_start", "span_end",
            "R", "form", "kappa_emit", "kappa_carry", "mechanism")
    with open(dest / OUT_CSV, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])
    return len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", default=DEFAULT_DEST,
                    help="deliverables dir holding redundant_segments.csv")
    ap.add_argument("--show-other", type=int, default=0, metavar="N",
                    help="print N residual mechanisms for rule iteration")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    dest = Path(args.dest)
    rows, summary = build(load_main(dest))
    summary["assignment_csv_rows"] = write_assignment(dest, rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    if args.show_other:
        for r in [r for r in rows if r["form"] == OTHER][:args.show_other]:
            print(f"--- {r['R']} | {r['window_id'][:12]}")
            print((r["mechanism"] or "")[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
