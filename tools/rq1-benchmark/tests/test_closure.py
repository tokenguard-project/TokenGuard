"""Closure tests for the v2 scorer: evidence-based completion, per-unit intent
outcomes, R3 main vs R3-first, strict UID diff, mask priority, harness/sample
normalisation and explicit undecided denominators.

These tests are synthetic: no trace body is read or written.
"""
from __future__ import annotations

import json
from pathlib import Path

from conftest import (LABEL_COLS, ad_entry, get_row, hit, label, make_ad_run,
                      make_hits, make_intent, make_release, manifest, num,
                      read_tsv, run_cli, score_rows, unit_rows, write_tsv)

COMPLETE_COLS = ["trace_id", "segment", "unit", "uid", "status", "completed",
                 "stage", "source", "reason", "outcome"]


def run_v2(tmp_path, release, *, hits=None, comp=None, intent_comp=None,
           ad=None, intent=None, mask_mode=None, prev=None, name="out", extra=()):
    out = tmp_path / name
    argv = ["--release", release, "--out", out, "--version", "v2"]
    def many(flag, value):
        if isinstance(value, (list, tuple)):
            return [flag, *map(str, value)]
        return [flag, str(value)]
    if hits:
        argv += many("--ineff-hits", hits)
    if comp:
        argv += ["--ineff-complete", str(comp)]
    if intent_comp:
        argv += ["--intent-complete", str(intent_comp)]
    if ad:
        argv += many("--ad-runs", ad)
    if intent:
        argv += many("--intent", intent)
    if mask_mode:
        argv += ["--mask-mode", mask_mode]
    if prev:
        argv += ["--prev", str(prev)]
    argv += list(extra)
    run_cli(argv)
    return out


def write_complete(tmp_path, rows, name="complete.tsv"):
    p = tmp_path / name
    write_tsv(p, COMPLETE_COLS, rows)
    return p


def total_row(out, family="ineff"):
    return get_row(score_rows(out), "全部", family, "ALL", basis="unit")


def test_closure_no_inputs_marks_every_positive_unjudged(tmp_path):
    labels = [label(f"U{i}", trace="T1") for i in range(16)]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    out = run_v2(tmp_path, rel)
    row = total_row(out)
    assert (num(row, "TP"), num(row, "FP"), num(row, "FN"), num(row, "TN"),
            num(row, "未判")) == (0, 0, 0, 0, 16)
    units = unit_rows(out)
    assert {u["result"] for u in units} == {"未判"}
    assert {u["miss_reason"] for u in units} == {"no_completion_evidence"}


def test_closure_hit_only_confirms_that_unit_not_others(tmp_path):
    labels = [label("HIT", trace="T1"), label("NOHIT", trace="T1"),
              label("NEG", trace="T1", y="0")]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    out = run_v2(tmp_path, rel, hits=make_hits(tmp_path, [hit("HIT")]))
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["HIT"]["result"] == "TP"
    assert by_unit["NOHIT"]["result"] == "未判"
    assert by_unit["NEG"]["result"] == "未判"
    row = total_row(out)
    assert (num(row, "TP"), num(row, "FN"), num(row, "TN"),
            num(row, "未判")) == (1, 0, 0, 2)


def test_closure_completed_zero_hit_is_fn_tn(tmp_path):
    labels = [label("P", trace="T1"), label("N", trace="T1", y="0")]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0",
                                      "status": "done"}])
    out = run_v2(tmp_path, rel, comp=comp)
    row = total_row(out)
    assert (num(row, "TP"), num(row, "FN"), num(row, "TN"),
            num(row, "未判")) == (0, 1, 1, 0)


def test_closure_trace_done_cannot_cover_failed_segment(tmp_path):
    labels = [label("A", trace="T1", segment="0"),
              label("B", trace="T1", segment="1")]
    rel = make_release(tmp_path, labels,
                       [manifest("T1", segment="0"), manifest("T1", segment="1")])
    comp = write_complete(tmp_path, [
        {"trace_id": "T1", "segment": "*", "status": "done"},
        {"trace_id": "T1", "segment": "1", "status": "failed"},
    ])
    out = run_v2(tmp_path, rel, comp=comp)
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["A"]["result"] == "FN"
    assert by_unit["B"]["result"] == "未判"
    row = total_row(out)
    assert (num(row, "FN"), num(row, "未判")) == (1, 1)


def test_closure_retry_last_status_wins_and_partial_unit_success(tmp_path):
    labels = [label("A", trace="T1", segment="0"),
              label("B", trace="T2", segment="0"),
              label("C", trace="T3", segment="0"),
              label("D", trace="T3", segment="0")]
    rel = make_release(tmp_path, labels,
                       [manifest("T1"), manifest("T2"), manifest("T3")])
    comp = write_complete(tmp_path, [
        # failed then retried successfully
        {"trace_id": "T1", "segment": "0", "status": "failed"},
        {"trace_id": "T1", "segment": "0", "status": "done"},
        # succeeded then the final attempt failed
        {"trace_id": "T2", "segment": "0", "status": "done"},
        {"trace_id": "T2", "segment": "0", "status": "failed"},
        # whole trace done, one unit succeeded, the other failed
        {"trace_id": "T3", "segment": "0", "status": "done"},
        {"trace_id": "T3", "segment": "0", "unit": "C", "status": "done"},
        {"trace_id": "T3", "segment": "0", "unit": "D", "status": "failed"},
    ])
    out = run_v2(tmp_path, rel, comp=comp)
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["A"]["result"] == "FN"
    assert by_unit["B"]["result"] == "未判"
    assert by_unit["C"]["result"] == "FN"
    assert by_unit["D"]["result"] == "未判"
    row = total_row(out)
    assert (num(row, "FN"), num(row, "未判")) == (2, 2)


def test_closure_unit_failure_overrides_hit_but_broad_failure_does_not(tmp_path):
    labels = [label("BROAD", trace="T1"), label("UNIT", trace="T2")]
    rel = make_release(tmp_path, labels, [manifest("T1"), manifest("T2")])
    hits = make_hits(tmp_path, [hit("BROAD"), hit("UNIT")])
    comp = write_complete(tmp_path, [
        # A broad trace failure is weaker than a confirmed unit hit.
        {"trace_id": "T1", "segment": "0", "status": "failed"},
        # A unit-specific final failure is stronger than an earlier hit.
        {"trace_id": "T2", "segment": "0", "unit": "UNIT", "status": "failed"},
    ])
    out = run_v2(tmp_path, rel, hits=hits, comp=comp)
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["BROAD"]["result"] == "TP"
    assert by_unit["UNIT"]["result"] == "未判"
    row = total_row(out)
    assert (num(row, "TP"), num(row, "未判")) == (1, 1)


def test_closure_fake_ok_and_missing_source_are_not_completed(tmp_path):
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"ok": True, "status": "done"}), encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"ok": False, "status": "failed",
                               "error": "boom"}), encoding="utf-8")
    labels = [label("G", trace="TG"), label("B", trace="TB"),
              label("M", trace="TM")]
    rel = make_release(tmp_path, labels,
                       [manifest("TG"), manifest("TB"), manifest("TM")])
    comp = write_complete(tmp_path, [
        {"trace_id": "TG", "segment": "0", "status": "ok",
         "source": str(good)},
        {"trace_id": "TB", "segment": "0", "status": "ok",
         "source": str(bad)},
        {"trace_id": "TM", "segment": "0", "status": "ok",
         "source": str(tmp_path / "missing.json")},
    ])
    out = run_v2(tmp_path, rel, comp=comp)
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["G"]["result"] == "FN"
    assert by_unit["B"]["result"] == "未判"
    assert by_unit["M"]["result"] == "未判"
    assert by_unit["B"]["miss_reason"] == "source_failed"
    assert by_unit["M"]["miss_reason"] == "source_missing"


def test_closure_negative_trace_all_uncompleted_is_unjudged_in_total(tmp_path):
    labels = [label("N1", trace="T1", part="b1", y="0"),
              label("N2", trace="T2", part="b1", y="0")]
    rel = make_release(tmp_path, labels,
                       [manifest("T1", part="b1"), manifest("T2", part="b1")])
    comp = write_complete(tmp_path, [
        {"trace_id": "T1", "segment": "0", "status": "failed"},
        {"trace_id": "T2", "segment": "0", "status": "failed"},
    ])
    out = run_v2(tmp_path, rel, comp=comp)
    rows = score_rows(out)
    part = get_row(rows, "八批", "ineff", "ALL", basis="unit")
    total = get_row(rows, "全部", "ineff", "ALL", basis="unit")
    assert (num(part, "未判"), num(total, "未判")) == (2, 2)
    assert (num(part, "TN"), num(total, "TN")) == (0, 0)


def test_closure_reply_and_event_units_are_counted(tmp_path):
    labels = [label("REPLY", calls="m0001", trace="T1"),
              label("EVENT", calls="e0001", trace="T1")]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    hits = make_hits(tmp_path, [hit("REPLY"), hit("EVENT")])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=hits, comp=comp)
    units = {u["unit"]: u for u in unit_rows(out)}
    assert units["REPLY"]["unit_kind"] == "reply"
    assert units["EVENT"]["unit_kind"] == "event"
    meta = json.loads((out / "score-meta.json").read_text(encoding="utf-8"))
    assert meta["unit_kind"] == {"reply": 1, "event": 1, "other": 0}


def test_closure_intent_no_case_is_fn_but_missing_rescue_is_unjudged(tmp_path):
    labels = [label("U1", family="intent", part="b1", trace="T1", segment="0"),
              label("U2", family="intent", part="b1", trace="T1", segment="0")]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1")])
    comp = write_complete(tmp_path, [
        {"trace_id": "T1", "segment": "0", "unit": "U1", "stage": "normal",
         "status": "no_case", "reason": "normal:no_case"},
        {"trace_id": "T1", "segment": "0", "unit": "U1", "stage": "rescue",
         "status": "no_case", "reason": "rescue:no_case"},
        {"trace_id": "T1", "segment": "0", "unit": "U2", "stage": "normal",
         "status": "no_case", "reason": "normal:no_case"},
        {"trace_id": "T1", "segment": "0", "unit": "U2", "stage": "rescue",
         "status": "missing_answer", "reason": "rescue:missing_answer"},
    ])
    out = run_v2(tmp_path, rel, intent_comp=comp)
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["U1"]["result"] == "FN"
    assert by_unit["U2"]["result"] == "未判"
    assert by_unit["U2"]["miss_reason"] == "missing_answer"
    row = get_row(score_rows(out), "八批", "intent", "ALL", basis="unit")
    assert (num(row, "FN"), num(row, "未判")) == (1, 1)


def test_closure_intent_trace_done_cannot_infer_unit_no_case(tmp_path):
    labels = [label("U1", family="intent", part="b1")]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1")])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0",
                                      "status": "done"}])
    out = run_v2(tmp_path, rel, intent_comp=comp)
    u = unit_rows(out)[0]
    assert u["result"] == "未判"
    assert u["miss_reason"] == "no_unit_completion"


def test_closure_intent_cannot_decide_and_verdict_none(tmp_path):
    labels = [label("U1", family="intent", part="b1"),
              label("U2", family="intent", part="b1"),
              label("U3", family="intent", part="b1")]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1")])
    intent = make_intent(tmp_path, results=[
        {"unit": "U1", "verdict": "CANNOT_DECIDE"},
        {"unit": "U2", "verdict": None},
        {"unit": "U3", "verdict": "NOT_REDUNDANT"},
    ])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, intent=intent, intent_comp=comp)
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["U1"]["result"] == "未判"
    assert by_unit["U1"]["miss_reason"] == "cannot_decide"
    assert by_unit["U2"]["result"] == "未判"
    assert by_unit["U2"]["miss_reason"] == "verdict_none"
    assert by_unit["U3"]["result"] == "FN"


def test_closure_intent_kind_string_does_not_soften_true_hit(tmp_path):
    labels = [label("U1", family="intent", part="b1"),
              label("U2", family="intent", part="b1")]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1")])
    ad = make_ad_run(tmp_path, trace="T1", units=["U1", "U2"], old={
        "U1": [["reply_repeat:v3", "det", "src", "E.1", ""]],
        "U2": [["verification_gap", "det", "src", "E.2", "criteria=K9"]],
    })
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, ad=ad, intent_comp=comp)
    by_unit = {u["unit"]: u for u in unit_rows(out)}
    assert by_unit["U1"]["result"] == "TP"
    assert by_unit["U2"]["result"] == "R3"


def test_closure_intent_main_r_and_r3first_are_separate(tmp_path):
    labels = [label("HARD", family="intent", part="b1"),
              label("SOFT", family="intent", part="b1"),
              label("MISS", family="intent", part="b1")]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1")])
    ad = make_ad_run(tmp_path, trace="T1", units=["HARD", "SOFT"], old={
        "HARD": [["contract_violation", "det", "src", "E.1", ""]],
        "SOFT": [["verification_gap", "det", "src", "E.2", "criteria=K9"]],
    })
    intent = make_intent(tmp_path, results=[
        {"unit": "MISS", "verdict": "NOT_REDUNDANT"},
    ])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, ad=ad, intent=intent, intent_comp=comp)
    rows = score_rows(out)
    main = get_row(rows, "八批", "intent", "ALL", basis="unit")
    r3 = get_row(rows, "八批", "intent", "ALL", basis="r3first")
    assert (num(main, "TP"), num(main, "FN"), num(main, "R3")) == (1, 1, 1)
    assert main["R"] == "0.333333"
    assert main["R3_first_R"] == "0.500000"
    assert (num(r3, "TP"), num(r3, "FN"), num(r3, "R3")) == (1, 1, 0)
    assert r3["R"] == "0.500000"


def test_closure_single_type_equals_per_label_without_multi(tmp_path):
    labels = [
        label("P1", trace="T1", type="F.1"),
        label("N1", trace="T1", y="0", type="F.1"),
        label("N2", trace="T1", y="0", type="F.1"),
        label("P2", trace="T1", type="A.2"),
        label("NB", trace="T1", y="0", type=""),
    ]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    hits = make_hits(tmp_path, [hit("P1", type="F.1"),
                                hit("N1", type="F.1"),
                                hit("NB", type="F.1")])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=hits, comp=comp)
    rows = score_rows(out)
    for typ in ("F.1", "A.2", "ALL"):
        a = get_row(rows, "全部", "ineff", typ, basis="single_type")
        b = get_row(rows, "全部", "ineff", typ, basis="per_label")
        if a is None or b is None:
            continue
        assert [num(a, c) for c in ("TP", "FP", "FN", "TN", "未判")] == \
               [num(b, c) for c in ("TP", "FP", "FN", "TN", "未判")], typ
    f1 = get_row(rows, "全部", "ineff", "F.1", basis="single_type")
    assert (num(f1, "TP"), num(f1, "FP"), num(f1, "TN"), num(f1, "FN")) == (
        1, 2, 1, 0)


def test_closure_mask_default_excludes_and_second_hit_cannot_resurrect(tmp_path):
    labels = [label("U1", trace="T1", type="F.1")]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    h1 = make_hits(tmp_path, [hit("U1", type="F.1")], name="h1.tsv")
    h2 = make_hits(tmp_path, [hit("U1", type="F.1", detector="d2")], name="h2.tsv")
    ad = make_ad_run(tmp_path, trace="T1", units=["U1"], old={
        "U1": [ad_entry("rule", "A.1")],
    })
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, hits=[str(h1), str(h2)], comp=comp, ad=ad,
                 name="default")
    row = get_row(score_rows(out), "原有", "ineff", "ALL", basis="unit")
    assert (num(row, "TP"), num(row, "FP"), num(row, "遮罩")) == (0, 0, 1)
    wide = run_v2(tmp_path, rel, hits=[str(h1), str(h2)], comp=comp, ad=ad,
                  mask_mode="wide", name="wide")
    row = get_row(score_rows(wide), "原有", "ineff", "ALL", basis="unit")
    assert (num(row, "TP"), num(row, "遮罩")) == (1, 1)


def _prev_row(uid, unit, family="ineff", typ="F.1", result="TN",
              detectors="", part="原有", harness="Claude Code"):
    return {"uid": uid, "result": result, "detectors": detectors,
            "family": family, "type": typ, "type_old": "", "trace_id": "T1",
            "segment": "0", "unit": unit, "part": part, "batch": "",
            "in_scope": "1", "harness": harness, "y": "1", "how": "",
            "label_types": typ, "pred_types": "", "masked": "",
            "miss_reason": ""}


def test_closure_diff_matches_uid_not_shared_unit(tmp_path):
    labels = [label("U1", trace="T1", type="F.1")]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    hits = make_hits(tmp_path, [hit("U1")])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    prev = tmp_path / "prev.tsv"
    write_tsv(prev, ["uid", "result", "detectors", "family", "type", "type_old",
                     "trace_id", "segment", "unit", "part", "batch", "in_scope",
                     "harness", "y", "how", "label_types", "pred_types",
                     "masked", "miss_reason"], [
        _prev_row("redundancy:T1:0:U1", "U1", family="redundancy", typ="A.1"),
        _prev_row("ineff:T2:0:U2", "U2", result="FN"),
    ])
    out = run_v2(tmp_path, rel, hits=hits, comp=comp, prev=prev)
    diffs = read_tsv(out / "diff.tsv")
    assert diffs == []
    added = read_tsv(out / "diff-added.tsv")
    removed = read_tsv(out / "diff-removed.tsv")
    assert [r["uid"] for r in added] == ["ineff:T1:0:U1"]
    # Both previous rows are absent by UID: the cross-family UID must not be
    # borrowed for the current ineff row, and the genuinely missing U2 is gone.
    assert {r["uid"] for r in removed} == {"redundancy:T1:0:U1", "ineff:T2:0:U2"}
    meta = json.loads((out / "score-meta.json").read_text(encoding="utf-8"))
    assert meta["diff_added"] == 1 and meta["diff_removed"] == 2


def test_closure_diff_separates_result_from_literal_description(tmp_path):
    labels = [label("OK", trace="T1", type="F.1"),
              label("FLIP", trace="T1", type="F.1")]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    hits = make_hits(tmp_path, [hit("OK", detector="new-det")])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    prev = tmp_path / "prev.tsv"
    write_tsv(prev, ["uid", "result", "detectors", "family", "type", "type_old",
                     "trace_id", "segment", "unit", "part", "batch", "in_scope",
                     "harness", "y", "how", "label_types", "pred_types",
                     "masked", "miss_reason"], [
        _prev_row("ineff:T1:0:OK", "OK", result="TP", detectors="old-det"),
        _prev_row("ineff:T1:0:FLIP", "FLIP", result="TP", detectors=""),
    ])
    out = run_v2(tmp_path, rel, hits=hits, comp=comp, prev=prev)
    diffs = {r["uid"]: r for r in read_tsv(out / "diff.tsv")}
    ok = diffs["ineff:T1:0:OK"]
    flip = diffs["ineff:T1:0:FLIP"]
    assert (ok["result_changed"], ok["desc_changed"]) == ("", "1")
    assert (flip["result_changed"], flip["desc_changed"]) == ("1", "")
    meta = json.loads((out / "score-meta.json").read_text(encoding="utf-8"))
    assert meta["diff_result_changes"] == 1
    assert meta["diff_desc_only"] == 1


def test_closure_manifest_harness_wins_and_copilot_cursor_merge(tmp_path):
    labels = [label("U1", trace="T1", harness="Copilot CLI"),
              label("U2", trace="T2", harness="Cursor IDE"),
              label("U3", trace="T3", harness="SpecStory")]
    rel = make_release(tmp_path, labels, [
        manifest("T1", harness="GitHub Copilot"),
        manifest("T2", harness="Cursor IDE"),
        manifest("T3", harness="SpecStory (IDE not recorded)"),
    ])
    hits = make_hits(tmp_path, [hit("U1", harness="Copilot CLI"),
                                hit("U2", harness="Cursor IDE"),
                                hit("U3", harness="SpecStory")])
    comp = write_complete(tmp_path, [{"trace_id": t, "segment": "0"}
                                     for t in ("T1", "T2", "T3")])
    out = run_v2(tmp_path, rel, hits=hits, comp=comp)
    rows = score_rows(out)
    harnesses = {r["harness"] for r in rows if r["family"] == "ineff"
                 and r["type"] == "ALL" and r["basis"] == "unit"}
    assert "Copilot" in harnesses and "Cursor" in harnesses
    assert "Copilot CLI" not in harnesses and "GitHub Copilot" not in harnesses
    assert "Cursor IDE" not in harnesses
    assert "SpecStory (IDE not recorded)" in harnesses


def test_closure_sample_dedup_and_scope_filter(tmp_path):
    labels = [label("U1", family="intent", part="b1", trace="T1", y="0")]
    rel = make_release(tmp_path, labels, [manifest("T1", part="b1", harness="Claude Code")])
    intent = make_intent(tmp_path, results=[
        {"unit": "N1", "verdict": "REDUNDANT", "kind": "reply_repeat:v3"},
        {"unit": "N4", "verdict": "REDUNDANT", "kind": "intent_violation:v1"},
    ], sends=[
        {"unit": "N1", "cohort": "label0", "harness": "Claude Code", "label_y": "0"},
        {"unit": "N1", "cohort": "label0", "harness": "Claude Code", "label_y": "0"},
        {"unit": "N2", "cohort": "label0", "harness": "Claude Code", "label_y": "0",
         "trace": "TOUT"},
        {"unit": "N3", "cohort": "label0", "harness": "Claude Code", "label_y": "1"},
        {"unit": "N4", "cohort": "label0", "harness": "Cursor IDE", "label_y": "0"},
    ])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    out = run_v2(tmp_path, rel, intent=intent, intent_comp=comp)
    rows = score_rows(out)
    row = get_row(rows, "八批", "intent", "ALL", basis="unit")
    assert (num(row, "sample_n"), num(row, "sample_answered"),
            num(row, "sample_fp"), num(row, "sample_fp_any")) == (2, 2, 1, 2)
    meta = json.loads((out / "score-meta.json").read_text(encoding="utf-8"))
    assert meta["sample_duplicates_removed"] == 1
    assert meta["sample_out_of_scope_removed"] == 1
    assert meta["sample_nonzero_label_removed"] == 1


def test_closure_undecided_denominator_is_explicit(tmp_path):
    labels = [label("P", trace="T1"), label("N", trace="T2", y="0"),
              label("C", trace="T3")]
    rel = make_release(tmp_path, labels,
                       [manifest("T1"), manifest("T2"), manifest("T3")])
    comp = write_complete(tmp_path, [
        {"trace_id": "T1", "segment": "0", "status": "failed"},
        {"trace_id": "T2", "segment": "0", "status": "failed"},
        {"trace_id": "T3", "segment": "0", "status": "done"},
    ])
    out = run_v2(tmp_path, rel, comp=comp)
    row = total_row(out)
    assert (num(row, "TP"), num(row, "FP"), num(row, "FN"), num(row, "TN"),
            num(row, "未判")) == (0, 0, 1, 0, 2)
    assert row["P_denom"] == "0"
    assert row["R_denom"] == "1"
    assert row["R_all"] == "0.000000"
    und = read_tsv(out / "undecided.tsv")
    assert sum(int(r["count"]) for r in und) == 2


def test_closure_v1_corridor_is_unchanged(tmp_path):
    labels = [label("P", trace="T1"), label("N", trace="T1", y="0")]
    rel = make_release(tmp_path, labels, [manifest("T1")])
    comp = write_complete(tmp_path, [{"trace_id": "T1", "segment": "0"}])
    # v1 ignores the new completion list and uses AD run presence.
    out = tmp_path / "v1"
    ad = make_ad_run(tmp_path, trace="T1", units=[], old={})
    run_cli(["--release", rel, "--ad-runs", ad, "--ineff-complete", comp,
             "--out", out])
    row = get_row(score_rows(out), "原有", "ineff", "ALL")
    # The frozen v1 corridor does not add a TN count for zero-hit negatives;
    # only the v2 table does.  Preserve that exact old behaviour here.
    assert (num(row, "FN"), num(row, "TN")) == (1, 0)
    out2 = tmp_path / "v1missing"
    run_cli(["--release", rel, "--out", out2])
    row2 = get_row(score_rows(out2), "原有", "ineff", "ALL")
    # v1 has no completion-list notion: a zero-hit positive is FN even with
    # no replay directory, and a zero-hit negative is out-row TN but is not
    # added to the count table.
    assert (num(row2, "FN"), num(row2, "TN"), num(row2, "未判")) == (1, 0, 0)
